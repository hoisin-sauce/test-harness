"""Maintainability ratchet for broad exception handlers.

Phase 7 of HARNESS_REFACTOR_PLAN.md: broad except (Exception/BaseException/bare)
handlers are tracked per module; refactors may reduce them but must not add new
ones beyond the recorded baseline. New harness modules start at zero.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"

# Baseline recorded 2026-12-25 after phase 7 task-plugin cleanup.
# Update only when intentionally lowering a number.
BROAD_EXCEPT_BASELINE: dict[str, int] = {
    "tools/design.py": 7,
    "tools/design_contract.py": 3,
    "tools/gui_config.py": 2,
    "tools/harness/analysis.py": 10,
    "tools/harness/context.py": 2,
    "tools/harness/editing.py": 10,
    "tools/harness/design/stage.py": 7,
    "tools/harness/gui/config.py": 2,
    "tools/harness/gui/controller.py": 5,
    "tools/harness/gui/widgets.py": 10,
    "tools/harness/phase/executor.py": 42,
    "tools/harness/phase/runner.py": 11,
    "tools/harness/prompting/context.py": 6,
    "tools/harness/prompting/files.py": 3,
    "tools/harness/prompting/parsing.py": 2,
    "tools/harness/prompting/protocol.py": 2,
    "tools/harness/repair/prefetch.py": 3,
    "tools/harness/repair/stubs.py": 1,
    "tools/harness/runner/attempts.py": 9,
    "tools/harness/runner/cli.py": 2,
    "tools/harness/runner/gates.py": 11,
    "tools/harness/runner/process.py": 10,
    "tools/harness/runner/task_lint.py": 1,
    "tools/harness/runner/task_loader.py": 2,
    "tools/harness/runtime/concurrency.py": 7,
    "tools/harness/runtime/server.py": 11,
    "tools/harness/runtime/slots.py": 7,
    "tools/harness/runtime/transport.py": 16,
    "tools/integrity.py": 1,
    "tools/longscope_twoagent.py": 11,
    "tools/oracle.py": 8,
}


def broad_except_count(path: Path) -> int:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    except (OSError, SyntaxError):
        return 0
    n = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        typ = node.type
        if typ is None:
            n += 1
        elif isinstance(typ, ast.Name) and typ.id in ("Exception", "BaseException"):
            n += 1
    return n


def scan(root: Path | None = None) -> dict[str, int]:
    root = ROOT if root is None else Path(root)
    out: dict[str, int] = {}
    tools = root / "tools"
    paths = list((tools / "harness").rglob("*.py")) if (tools / "harness").is_dir() else []
    for name in ("longscope_twoagent.py", "longscope_task.py", "outcome.py",
                 "oracle.py", "integrity.py", "workspace_guard.py",
                 "design.py", "design_contract.py", "harness_gui.py",
                 "gui_config.py"):
        p = tools / name
        if p.is_file():
            paths.append(p)
    for p in sorted(set(paths)):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root).as_posix() if root in p.parents or p.is_relative_to(root) else p.as_posix()
        count = broad_except_count(p)
        if count:
            out[rel] = count
    return out


def check_ratchet(root: Path | None = None) -> dict:
    counts = scan(root)
    violations = []
    for rel, count in sorted(counts.items()):
        allowed = BROAD_EXCEPT_BASELINE.get(rel, 0)
        if count > allowed:
            violations.append(f"{rel}: {count} broad excepts > baseline {allowed}")
    return {"ok": not violations, "counts": counts,
            "total": sum(counts.values()), "violations": violations}
