"""Task bundle loading, workspace seeding, reference overlay and corpus loading.

Extracted from tools/longscope_task.py (docs/plans/HARNESS_REFACTOR_PLAN.md Phase 6).
The runner keeps thin facades that pass its mutable module globals
(TASKS/RUNS/REPO/PY) so existing monkeypatches remain effective.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import workspace_guard as _wg


def load_task(tid: str, *, tasks_dir: Path) -> dict:
    p = Path(tasks_dir) / tid / "task.json"
    return json.loads(p.read_text(encoding="utf-8"))


def copy_ignore(repo: Path):
    """Ignore build/runtime junk without dropping source packages named cache."""
    repo_res = Path(repo).resolve()

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        try:
            is_root = Path(dirpath).resolve() == repo_res
        except OSError:
            is_root = False
        for name in names:
            if name in {".venv", "__pycache__", ".pytest_cache", ".hypothesis"}:
                ignored.add(name)
            elif name == "cache" and is_root:
                ignored.add(name)
        return ignored

    return _ignore


def seed_workspace(tid: str, *, runs_dir: Path, repo: Path,
                   suffix: str = "") -> Path:
    runs_dir = Path(runs_dir)
    repo_path = Path(repo)
    if not repo_path.is_dir():
        raise RuntimeError(f"task repository does not exist: {repo_path}")
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"ls{tid}-{stamp}{suffix}"
    n = 1
    while True:
        ws = runs_dir / (base if n == 1 else f"{base}-{n}")
        try:
            ws.mkdir()
            break
        except FileExistsError:
            n += 1
    ok = False
    try:
        shutil.copytree(repo_path, ws, ignore=copy_ignore(repo_path),
                        dirs_exist_ok=True)
        ok = True
    finally:
        if not ok:
            shutil.rmtree(ws, ignore_errors=True)
    return ws


def verify_task_seed(task: dict | None, ws: Path, repo: Path | None) -> list[str]:
    """Return setup-identity mismatches between the seeded workspace and task repo.

    Generic preflight: if the task names a repo, existing required files and the
    declared package directory must come from that repo, not a stale default.
    """
    task = task or {}
    if repo is None or not str(repo).strip():
        return []
    repo_path = Path(repo)
    ws = Path(ws)
    issues: list[str] = []
    if not repo_path.is_dir():
        return [f"task repository does not exist: {repo_path}"]
    declared_repo = str(task.get("_repo_root") or "").strip()
    if declared_repo:
        try:
            if Path(declared_repo).resolve() != repo_path.resolve():
                issues.append(
                    f"seeded workspace repo {repo_path} does not match task repo "
                    f"{Path(declared_repo).resolve()}")
        except OSError:
            issues.append(f"cannot resolve task repo path: {declared_repo}")
    for raw in task.get("required_files") or []:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if not rel:
            continue
        src = repo_path / rel
        if not src.is_file():
            continue
        try:
            src_bytes = src.read_bytes()
        except OSError:
            continue
        dst = ws / rel
        if not dst.is_file():
            issues.append(
                f"seeded workspace missing required file {rel} from {repo_path}")
            continue
        try:
            if dst.read_bytes() != src_bytes:
                issues.append(
                    f"seeded workspace differs from task repo for {rel} "
                    f"(expected content of {repo_path / rel})")
        except OSError:
            issues.append(f"seeded workspace unreadable for {rel}")
    pkg = str(task.get("package") or "").strip().replace("\\", "/").strip("/")
    if pkg and (repo_path / pkg).is_dir():
        try:
            repo_py = list((repo_path / pkg).glob("*.py"))
        except OSError:
            repo_py = []
        if repo_py and not (ws / pkg).is_dir():
            issues.append(
                f"seeded workspace lacks task package {pkg}/ from {repo_path}")
    return issues


def copy_tests(src: Path, ws: Path) -> int:
    """Copy task tests under ``ws/tests/test_ls_<dir>_...`` names.

    Nested/flat flattening collisions (``sub/test_h.py`` vs
    ``sub_test_h.py``) are disambiguated with a deterministic suffix so no
    test file is silently overwritten.
    """
    n = 0
    src = Path(src)
    ws = Path(ws)
    if not src.exists():
        return 0
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(src.rglob("*.py")) if f.is_file()]
    rels = [f.relative_to(src).as_posix() for f in files]
    names = _wg.map_test_names(src.name, rels)
    for f, rel in zip(files, rels):
        shutil.copy2(f, ws / "tests" / names[rel])
        n += 1
    return n


def overlay_reference(task_dir: Path, ws: Path, *, py: Path | str) -> int:
    """Overlay reference files, then run the top-level ``apply.py`` last.

    Regular reference files are copied first so ``apply.py`` sees the complete
    reference tree and its edits are final. Only the top-level
    ``reference/apply.py`` is executed; nested files named ``apply.py`` are
    ordinary reference files and are preserved. If ``apply.py`` fails, any
    static overlays applied by this call are rolled back before re-raising.
    """
    task_dir = Path(task_dir)
    ws = Path(ws)
    ref = task_dir / "reference"
    n = 0
    if not ref.exists():
        return 0
    apply_py = ref / "apply.py"
    backups: list[tuple[Path, bool, bytes | None]] = []

    def _backup(dst: Path) -> None:
        if any(b[0] == dst for b in backups):
            return
        try:
            existed = dst.is_file()
            data = dst.read_bytes() if existed else None
        except OSError:
            existed, data = False, None
        backups.append((dst, existed, data))

    def _rollback() -> None:
        for dst, existed, data in reversed(backups):
            try:
                if existed and data is not None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                elif not existed and dst.exists():
                    dst.unlink()
            except OSError:
                pass

    try:
        for f in sorted(ref.rglob("*")):
            if f.is_dir() or f == apply_py:
                continue
            rel = f.relative_to(ref)
            dst = ws / rel
            _backup(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
        if apply_py.is_file():
            subprocess.run([str(py), str(apply_py)], cwd=str(ws),
                           check=True, timeout=300)
            n += 1
    except BaseException:
        _rollback()
        raise
    return n


def build_reference_tree(task_dir: Path, task: dict, *, repo: Path,
                         overlay_fn: Callable[[Path, Path], int]) -> tuple[Path | None, Path | None]:
    """Seed a temporary copy of repo with the task reference implementation."""
    task_dir = Path(task_dir)
    ref = task_dir / "reference"
    if not ref.exists():
        return None, None
    root = Path(tempfile.mkdtemp(prefix=f"lsref-{task.get('id', 'task')}-"))
    ws = root / "ws"
    try:
        shutil.copytree(Path(repo), ws, ignore=copy_ignore(Path(repo)))
        overlay_fn(task_dir, ws)
    except Exception as exc:
        shutil.rmtree(root, ignore_errors=True)
        raise RuntimeError(f"reference workspace build failed: {exc}") from exc
    return ws, root


def load_corpus_for_run(corpus_path: str | Path) -> tuple[dict | None, str | None]:
    """Load checked-in golden captures; never silently recapture at runtime."""
    p = Path(corpus_path)
    golden = p.with_name("corpus.golden.json")
    if golden.exists():
        try:
            data = json.loads(golden.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"cannot read {golden.name}: {exc}"
        try:
            spec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            spec = None
        if spec is not None and isinstance(data, dict) and data.get("spec") is not None:
            if data.get("spec") != spec:
                return None, f"{golden.name} is stale: spec differs from {p.name}"
        if not isinstance(data, dict) or not data.get("cases"):
            return None, f"{golden.name} has no recorded cases"
        return data, None
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"cannot read {p.name}: {exc}"
        if isinstance(data, dict) and data.get("cases"):
            return data, None
        return None, (f"{golden.name} is missing for spec-only {p.name}; "
                      "run with --record-corpus to capture golden data")
    return None, f"corpus file not found: {p}"
