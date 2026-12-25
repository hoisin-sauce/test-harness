"""Test-integrity lock for the long-scope harness.

Evaluator-authored tests (visible and hidden) and test-infrastructure files
(``conftest.py``, pytest config, etc.) are recorded at seed time.  Edits to
locked paths are rejected by ``apply_edits``; before each gate the visible
copies are verified/restored and any tamper is recorded for the outcome.

The workspace manifest never stores hidden test filenames or hashes; hidden
hashes stay in the in-memory ``Integrity`` object and are checked against the
isolated hidden snapshot only.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

try:
    from .workspace_guard import (
        is_evaluator_path,
        is_locked_path,
        is_test_infra_path,
        map_test_names,
        normalize_rel_path,
        resolve_workspace_path,
    )
except ImportError:  # loaded as a top-level module from tools/
    from workspace_guard import (
        is_evaluator_path,
        is_locked_path,
        is_test_infra_path,
        map_test_names,
        normalize_rel_path,
        resolve_workspace_path,
    )

__all__ = ["Integrity", "is_evaluator_path", "is_locked_path",
           "is_test_infra_path"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_sha256(path: Path | None) -> str | None:
    """Hash a regular file; return None for missing/directory/link errors."""
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        return _sha256(path)
    except OSError:
        return None


def _rel_posix(rel: str) -> str:
    return normalize_rel_path(str(rel))


def _is_link(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        fn = getattr(os.path, "isjunction", None)
        return bool(fn and fn(path))
    except OSError:
        return False


def _remove_replacement(path: Path) -> None:
    """Remove a file/symlink/directory occupying a restore destination."""
    if _is_link(path):
        try:
            path.unlink()
        except OSError:
            try:
                path.rmdir()
            except OSError:
                pass
        return
    if path.is_dir():
        shutil.rmtree(path)
        return
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


class Integrity:
    """Hash manifest + verification/restore for one task run."""

    def __init__(self, ws: Path, task_dir: Path | None, task: dict) -> None:
        self.ws = Path(ws)
        self.task_dir = Path(task_dir) if task_dir is not None else None
        self.task = task or {}
        self.visible: dict[str, str] = {}
        self.hidden: dict[str, str] = {}
        self.infra: dict[str, str] = {}
        self.tampered: list[dict] = []
        self.restored: list[str] = []
        self.checks: int = 0
        self._lock = threading.RLock()
        self.manifest_path = self.ws / ".harness" / "integrity.json"

    # -- setup -----------------------------------------------------------
    def record(self) -> dict:
        """Hash visible copies and test infrastructure in ws, hidden sources in task dir."""
        with self._lock:
            self.visible = {}
            for rel in self.task.get("visible_test_paths") or []:
                rel_p = _rel_posix(rel)
                p = resolve_workspace_path(self.ws, rel_p, allow_tests=True,
                                           must_exist=True)
                digest = _file_sha256(p)
                if digest is not None:
                    self.visible[rel_p] = digest
            self.infra = {}
            for rel in ("conftest.py", "tests/conftest.py", "pytest.ini",
                        "pyproject.toml", "setup.cfg", "tox.ini",
                        "sitecustomize.py"):
                p = resolve_workspace_path(self.ws, rel, allow_tests=True,
                                           must_exist=True)
                digest = _file_sha256(p)
                if digest is not None:
                    self.infra[rel] = digest
            self.hidden = {}
            if self.task_dir is not None:
                hd = self.task_dir / "hidden"
                if hd.exists():
                    files = [f for f in sorted(hd.rglob("*.py")) if f.is_file()]
                    rels = [f.relative_to(hd).as_posix() for f in files]
                    names = map_test_names(hd.name, rels)
                    for f, rel_name in zip(files, rels):
                        digest = _file_sha256(f)
                        if digest is None:
                            continue
                        dst = f"tests/{names[rel_name]}"
                        self.hidden[dst] = digest
            self._write_manifest()
            return self.summary()

    def _write_manifest(self) -> None:
        """Write non-secret manifest data (no hidden filenames or hashes)."""
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            self.manifest_path.write_text(json.dumps(
                {"visible": dict(self.visible),
                 "infra": dict(self.infra),
                 "hidden_locked": len(self.hidden)}, indent=1),
                encoding="utf-8")
        except OSError:
            pass

    def summary(self) -> dict:
        with self._lock:
            return {
                "visible_locked": len(self.visible),
                "hidden_locked": len(self.hidden),
                "infra_locked": len(self.infra),
                "checks": self.checks,
                "tamper_attempts": list(self.tampered),
                "restored": list(self.restored),
                "ok": not self.tampered,
            }

    # -- verification ----------------------------------------------------
    def _visible_sources(self) -> dict[str, Path]:
        """Map generated visible-copy rel paths back to task source files."""
        if self.task_dir is None:
            return {}
        vis = self.task_dir / "visible"
        if not vis.is_dir():
            return {}
        try:
            files = [f for f in sorted(vis.rglob("*.py")) if f.is_file()]
        except OSError:
            return {}
        rels = [f.relative_to(vis).as_posix() for f in files]
        names = map_test_names(vis.name, rels)
        return {f"tests/{names[rel]}": f for f, rel in zip(files, rels)}

    def _visible_source_for(self, rel: str, sources: dict[str, Path]) -> Path | None:
        src = sources.get(rel)
        if src is not None and src.is_file():
            return src
        if rel.startswith("tests/test_ls_visible_"):
            orig = rel[len("tests/test_ls_visible_"):]
            if self.task_dir is not None:
                cand = self.task_dir / "visible" / orig
                if cand.is_file():
                    return cand
        return None

    def check_tree(self, tree: Path) -> dict:
        """Pure verification of evaluator tests and infra in *tree*.

        Thread-safe and side-effect free: returns ``{ok, tampered}`` without
        mutating shared state, so parallel branches can check independently.
        """
        tree = Path(tree)
        found: list[dict] = []
        with self._lock:
            expected_visible = dict(self.visible)
            expected_infra = dict(self.infra)
        for rel, expected in expected_visible.items():
            p = resolve_workspace_path(tree, rel, allow_tests=True, must_exist=True)
            actual = _file_sha256(p)
            if actual != expected:
                found.append({"path": rel, "expected": expected, "actual": actual})
        for rel, expected in expected_infra.items():
            p = resolve_workspace_path(tree, rel, allow_tests=True, must_exist=True)
            actual = _file_sha256(p)
            if actual != expected:
                found.append({"path": rel, "expected": expected, "actual": actual,
                              "kind": "test_infra"})
        return {"ok": not found, "tampered": found}

    def verify_and_restore(self, tree: Path) -> dict:
        """Verify evaluator tests and infra in *tree*; restore visible tests."""
        tree = Path(tree)
        with self._lock:
            self.checks += 1
            found: list[dict] = []
            restored: list[str] = []
            vis_sources = self._visible_sources()
            for rel, expected in self.visible.items():
                target = resolve_workspace_path(tree, rel, allow_tests=True)
                p = target if target is not None and target.is_file() else None
                actual = _file_sha256(p)
                if actual == expected:
                    continue
                src = self._visible_source_for(rel, vis_sources)
                logical = Path(tree) / rel
                can_restore = target is not None
                if not can_restore and src is not None and _is_link(logical):
                    # A final-component symlink pointing outside resolves to
                    # None in the guard; removing the link itself is still safe
                    # when its parent directory resolves inside the workspace.
                    parent_rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
                    can_restore = (not parent_rel or resolve_workspace_path(
                        tree, parent_rel, allow_tests=True) is not None)
                if src is not None and can_restore:
                    try:
                        _remove_replacement(logical)
                        logical.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, logical)
                        restored.append(rel)
                        try:
                            import run_journal as _rj
                            _rj.record_file_action(
                                tree, [rel], actor="harness",
                                reason="integrity_restore")
                        except Exception:
                            pass
                    except OSError:
                        pass
                found.append({"path": rel, "expected": expected, "actual": actual,
                              "restored_from_task": src is not None})
            for rel, expected in self.infra.items():
                p = resolve_workspace_path(tree, rel, allow_tests=True,
                                           must_exist=True)
                actual = _file_sha256(p)
                if actual != expected:
                    found.append({"path": rel, "expected": expected,
                                  "actual": actual, "kind": "test_infra"})
            self.tampered.extend(found)
            self.restored.extend(r for r in restored if r not in self.restored)
            self._write_manifest()
            return {"ok": not found, "tampered": found, "restored": restored}

    def verify_hidden(self, tree: Path) -> dict:
        """Verify hidden copies in *tree* against the task sources."""
        tree = Path(tree)
        with self._lock:
            self.checks += 1
            found: list[dict] = []
            for rel, expected in self.hidden.items():
                p = resolve_workspace_path(tree, rel, allow_tests=True,
                                           must_exist=True, allow_hidden=True)
                actual = _file_sha256(p)
                if actual != expected:
                    found.append({"path": rel, "expected": expected,
                                  "actual": actual, "kind": "hidden"})
            self.tampered.extend(found)
            self._write_manifest()
            return {"ok": not found, "tampered": found}
