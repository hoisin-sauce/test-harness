"""Maintainability ratchets for broad exceptions and module size.

Phase 7 of docs/plans/HARNESS_REFACTOR_PLAN.md: broad except (Exception/BaseException/bare)
handlers are tracked per module; refactors may reduce them but must not add new
ones beyond the recorded baseline. New harness modules start at zero.

Module size: new or already-under-cap modules must stay <= MODULE_LINE_CAP
physical lines. Legacy modules recorded in MODULE_LINE_BASELINE were already
over the cap; they may shrink but must never grow. Growth requires extracting
helpers/orchestration into new small modules rather than expanding a monolith.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"

MODULE_LINE_CAP = 1000

# Frozen legacy oversized modules (physical lines, recorded 2026-12-25 after
# the harness recovery fixes). Only lower these counts via refactoring.
MODULE_LINE_BASELINE: dict[str, int] = {
    "tools/contract_repair/containers.py": 1079,
    "tools/contract_repair/names.py": 1232,
    "harness/analysis.py": 2486,
    "harness/design/stage.py": 1805,
    "harness/design/test_audit.py": 2946,
    "harness/invariant/execution.py": 1026,
    "harness/invariant/prompts.py": 1027,
    "harness/invariant/support/case_coverage.py": 1181,
    "harness/invariant/support/contract_conformance.py": 1269,
    "harness/invariant/support/deterministic_semantics.py": 1843,
    "harness/invariant/support/public_rules.py": 1018,
    "harness/editing.py": 1452,
    "harness/gui/config.py": 1025,
    "harness/gui/widgets.py": 3598,
    "harness/phase/executor.py": 3397,
    "harness/prompting/files.py": 1038,
    "tools/longscope_twoagent.py": 2807,
    "tools/oracle.py": 1027,
}

# Baseline recorded 2026-12-25 after phase 7 task-plugin cleanup.
# Update only when intentionally lowering a number.
BROAD_EXCEPT_BASELINE: dict[str, int] = {
    "tools/design.py": 7,
    "tools/design_contract.py": 3,
    "tools/gui_config.py": 2,
    "harness/analysis.py": 10,
    "harness/context.py": 2,
    "harness/editing.py": 10,
    "harness/design/stage.py": 7,
    "harness/gui/config.py": 2,
    "harness/gui/controller.py": 5,
    "harness/gui/widgets.py": 10,
    "harness/phase/executor.py": 42,
    "harness/phase/runner.py": 11,
    "harness/prompting/context.py": 6,
    "harness/prompting/files.py": 3,
    "harness/prompting/parsing.py": 2,
    "harness/prompting/protocol.py": 2,
    "harness/repair/prefetch.py": 3,
    "harness/repair/stubs.py": 1,
    "harness/runner/attempts.py": 9,
    "harness/runner/cli.py": 2,
    "harness/runner/gates.py": 10,
    "harness/runner/process.py": 10,
    "harness/runner/task_lint.py": 1,
    "harness/runner/task_loader.py": 2,
    "harness/runtime/concurrency.py": 7,
    "harness/runtime/server.py": 11,
    "harness/runtime/slots.py": 7,
    "harness/runtime/transport.py": 16,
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
    harness = root / "harness"
    paths = list(harness.rglob("*.py")) if harness.is_dir() else []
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


def _module_paths(root: Path) -> list[Path]:
    tools = root / "tools"
    harness = root / "harness"
    paths = list(harness.rglob("*.py")) if harness.is_dir() else []
    if (tools / "contract_repair").is_dir():
        paths += list((tools / "contract_repair").rglob("*.py"))
    for name in ("longscope_twoagent.py", "longscope_task.py", "outcome.py",
                 "oracle.py", "integrity.py", "workspace_guard.py",
                 "design.py", "design_contract.py", "harness_gui.py",
                 "gui_config.py"):
        p = tools / name
        if p.is_file():
            paths.append(p)
    return [p for p in sorted(set(paths)) if "__pycache__" not in p.parts]


def _rel_path(root: Path, p: Path) -> str:
    if root in p.parents or p.is_relative_to(root):
        return p.relative_to(root).as_posix()
    return p.as_posix()


def module_line_count(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8-sig",
                                  errors="replace").splitlines())
    except OSError:
        return 0


def scan_module_lines(root: Path | None = None) -> dict[str, int]:
    root = ROOT if root is None else Path(root)
    return {_rel_path(root, p): module_line_count(p)
            for p in _module_paths(root)}


def check_module_size(
    root: Path | None = None, *,
    cap: int = MODULE_LINE_CAP,
    baseline: dict[str, int] | None = None,
) -> dict:
    baseline_map = (MODULE_LINE_BASELINE if baseline is None else baseline)
    line_counts = scan_module_lines(root)
    violations: list[str] = []
    for rel, lines in sorted(line_counts.items()):
        frozen = baseline_map.get(rel)
        if frozen is not None:
            if lines > int(frozen):
                violations.append(
                    f"{rel}: {lines} lines > frozen legacy baseline {frozen} "
                    f"(extract helpers into a new module <= {cap} lines)")
            continue
        if lines > cap:
            violations.append(
                f"{rel}: {lines} lines > module cap {cap} "
                "(split into smaller focused modules)")
    return {
        "ok": not violations,
        "line_counts": line_counts,
        "line_cap": cap,
        "line_baseline": dict(baseline_map),
        "violations": violations,
    }


def check_ratchet(root: Path | None = None) -> dict:
    root = ROOT if root is None else Path(root)
    counts = scan(root)
    violations = []
    for rel, count in sorted(counts.items()):
        allowed = BROAD_EXCEPT_BASELINE.get(rel, 0)
        if count > allowed:
            violations.append(f"{rel}: {count} broad excepts > baseline {allowed}")
    size_report = check_module_size(root)
    return {
        "ok": not violations and size_report["ok"],
        "counts": counts,
        "total": sum(counts.values()),
        "violations": violations,
        "line_counts": size_report["line_counts"],
        "line_cap": size_report["line_cap"],
        "line_baseline": size_report["line_baseline"],
        "line_violations": size_report["violations"],
    }
