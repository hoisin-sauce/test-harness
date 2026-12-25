"""Canonical workspace path safety helpers.

Every retrieval, packing and edit path must pass through this module so a
relative path can never escape the run workspace (via ``..``, absolute/drive
paths, NUL bytes, symlinks/junctions, or evaluator/control directories).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PureWindowsPath

CONTROL_DIRS = frozenset({".harness", ".git", ".hg", ".svn", ".venv",
                          "__pycache__", ".pytest_cache"})
TEST_INFRA_NAMES = frozenset({"conftest.py", "pytest.ini", "pyproject.toml",
                              "setup.cfg", "tox.ini", "sitecustomize.py"})
TEST_INFRA_PATHS = frozenset({"conftest.py", "tests/conftest.py"})


def _rel_parts(rel: str) -> list[str]:
    """Split a repository-relative path, dropping empty and ``.`` parts."""
    raw = str(rel or "").replace("\\", "/").lstrip("/")
    return [p for p in raw.split("/") if p not in ("", ".")]


def _cmp_seg(part: str) -> str:
    """Normalised segment for reserved-name comparisons.

    Windows paths are case-insensitive and silently strip trailing dots and
    spaces, so ``.Harness``/``tests.`` must not bypass reserved-name checks.
    """
    s = str(part).casefold()
    if os.name == "nt":
        s = s.rstrip(" .")
    return s


_CONTROL_CI = frozenset(_cmp_seg(p) for p in CONTROL_DIRS)
_TEST_INFRA_CI = frozenset(_cmp_seg(p) for p in TEST_INFRA_NAMES)


def _rel_posix(rel: str) -> str:
    return "/".join(_rel_parts(rel))


def normalize_rel_path(rel: str) -> str:
    """Canonical POSIX relative form with ``.``/empty segments removed."""
    return _rel_posix(rel)


def is_evaluator_path(rel: str) -> bool:
    """True for evaluator-owned tests under ``tests/`` (visible/hidden).

    Generated agent tests (``tests/test_agent_*.py``) are not evaluator paths.
    Dot-prefixed and case-variant paths are normalised so Windows cannot use
    ``./Tests/...`` to bypass the lock.
    """
    parts = [_cmp_seg(p) for p in _rel_parts(rel)]
    if len(parts) < 2 or parts[0] != "tests":
        return False
    return not parts[-1].startswith("test_agent_")


def is_test_infra_path(rel: str) -> bool:
    """True for files that can alter pytest collection/execution."""
    parts = [_cmp_seg(p) for p in _rel_parts(rel)]
    if not parts:
        return False
    name = parts[-1]
    if len(parts) == 1:
        return name in _TEST_INFRA_CI
    if parts[0] == "tests":
        return name in _TEST_INFRA_CI
    return False


def is_control_path(rel: str) -> bool:
    """True when any path component is a harness/VCS/runtime control dir."""
    return any(_cmp_seg(p) in _CONTROL_CI for p in _rel_parts(rel))


def is_locked_path(rel: str) -> bool:
    """Evaluator tests, test-infrastructure and control dirs are immutable."""
    return (is_evaluator_path(rel) or is_test_infra_path(rel)
            or is_control_path(rel))


def is_harness_generated_test_path(rel: str) -> bool:
    """True for the harness's own per-phase generated self-test files."""
    parts = [_cmp_seg(p) for p in _rel_parts(rel)]
    if len(parts) < 2 or parts[0] != "tests":
        return False
    name = parts[-1]
    return name.startswith("test_agent_phase") and name.endswith(".py")


def is_locked_for_edit(rel: str, tracked_generated=(), *,
                       exists: bool | None = None) -> bool:
    """True when *rel* is immutable for model edits.

    Repository tests are locked. The only editable test exception is the
    harness's own generated per-phase self-test (or a path recorded in the
    generated-tests manifest, or creation of a brand-new test-agent file) so
    pre-existing repo tests whose names happen to start with ``test_agent_``
    stay protected.
    """
    if is_locked_path(rel):
        return True
    parts = _rel_parts(rel)
    if len(parts) >= 2 and _cmp_seg(parts[0]) == "tests":
        base = _cmp_seg(parts[-1])
        if not base.startswith("test_agent_"):
            return True
        norm = "/".join(parts)
        if is_harness_generated_test_path(norm):
            return False
        tracked = {str(x).replace("\\", "/").lstrip("/") for x in (tracked_generated or ())}
        if norm in tracked:
            return False
        if exists is False:
            return False
        return True
    return False


def flatten_test_name(dir_name: str, rel_posix: str) -> str:
    """Legacy flattened test filename for a task test directory."""
    return f"test_ls_{dir_name}_{str(rel_posix).replace('/', '_')}"


def map_test_names(dir_name: str, rel_paths) -> dict[str, str]:
    """Map source-relative Python paths to flattened destination names.

    Non-colliding paths keep the historical ``test_ls_<dir>_<rel>`` name.
    Paths whose flattened names collide (``sub/test_h.py`` vs
    ``sub_test_h.py``, including case variants) get a deterministic hash
    suffix so one file never silently overwrites another.
    """
    rels = sorted({str(r).replace("\\", "/").lstrip("/") for r in rel_paths})
    base = {r: flatten_test_name(dir_name, r) for r in rels}
    counts: dict[str, int] = {}
    for name in base.values():
        key = name.casefold()
        counts[key] = counts.get(key, 0) + 1
    out: dict[str, str] = {}
    used: set[str] = set()
    for rel in rels:
        name = base[rel]
        if counts[name.casefold()] > 1:
            stem, ext = (name[:-3], ".py") if name.endswith(".py") else (name, "")
            digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:10]
            candidate = f"{stem}__{digest}{ext}"
            n = 2
            while candidate.casefold() in used:
                candidate = f"{stem}__{digest}_{n}{ext}"
                n += 1
            name = candidate
        used.add(name.casefold())
        out[rel] = name
    return out


def is_workspace_relative(path: str | Path, ws: str | Path) -> bool:
    """True when ``path`` resolves inside ``ws``."""
    try:
        base = Path(ws).resolve()
        target = Path(path).resolve()
        target.relative_to(base)
        return True
    except (OSError, ValueError):
        return False


def resolve_workspace_path(ws: str | Path, rel: str, *, allow_tests: bool = False,
                           must_exist: bool = False,
                           require_root_exists: bool = False,
                           allow_hidden: bool = False,
                           allow_create: bool = False) -> Path | None:
    """Resolve a repository-relative path safely inside ``ws``.

    Returns ``None`` for absolute/drive paths, ``..`` escapes, NUL bytes,
    control directories, evaluator tests (unless ``allow_tests``) and any path
    whose canonical target leaves the workspace (including symlink/junction
    escapes). Dot-prefixed and case-variant control/evaluator/test-infra
    paths are rejected so Windows case-folding cannot bypass the guards.
    """
    raw = str(rel or "")
    if not raw or "\x00" in raw:
        return None
    win = PureWindowsPath(raw)
    if win.is_absolute() or win.drive or raw.startswith(("/", "\\")):
        return None
    parts = _rel_parts(raw)
    if not parts:
        return None
    if any(p == ".." for p in parts):
        return None
    if any(_cmp_seg(p) in _CONTROL_CI for p in parts):
        return None
    rel_posix = "/".join(parts)
    if "test_ls_hidden_" in parts[-1].casefold() and not allow_hidden:
        return None
    if not allow_tests and is_evaluator_path(rel_posix):
        return None
    if is_test_infra_path(rel_posix) and not allow_tests:
        return None
    ws_path = Path(ws)
    try:
        ws_resolved = ws_path.resolve()
    except OSError:
        return None
    if (require_root_exists and not allow_create
            and len(parts) > 1 and _cmp_seg(parts[0]) != "tests"):
        if not (ws_path / parts[0]).exists():
            return None
    try:
        candidate = (ws_path / rel_posix).resolve()
    except OSError:
        return None
    try:
        candidate.relative_to(ws_resolved)
    except ValueError:
        return None
    if must_exist and not candidate.exists():
        return None
    return candidate


def relative_to_workspace(path: str | Path, ws: str | Path) -> str | None:
    """Return a POSIX relative path when ``path`` is inside ``ws``."""
    try:
        return Path(path).resolve().relative_to(Path(ws).resolve()).as_posix()
    except (OSError, ValueError):
        return None
