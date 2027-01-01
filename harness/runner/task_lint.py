"""Task-bundle schema linter for buildchain/longscope/<task>/ bundles.

Phase 6 of docs/plans/HARNESS_REFACTOR_PLAN.md: validate task metadata, visible/hidden/
reference files, phase graph, phase test references, relations expected-kind
coverage, and checked-in corpus golden captures before/without executing tasks.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _safe_rel(value: object) -> bool:
    s = str(value or "").strip().replace("\\", "/")
    if not s or "\x00" in s or s.startswith("/"):
        return False
    return not any(part == ".." for part in s.split("/"))


def _lint_relations(task_dir: Path, task: dict, errors: list[str]) -> None:
    rel_path = task_dir / "relations.py"
    declared = task.get("relations")
    if declared is not None or rel_path.exists():
        if not rel_path.is_file():
            errors.append("relations declared but relations.py is missing")
            return
    else:
        return
    try:
        tree = ast.parse(rel_path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        errors.append(f"relations.py syntax error: {exc}")
        return
    funcs = {n.name for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name.startswith("relation_")}
    expected = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "EXPECTED_KIND":
                    try:
                        expected = ast.literal_eval(node.value)
                    except Exception:
                        errors.append("relations.py EXPECTED_KIND is not a literal dict")
                        expected = {}
    if not funcs:
        errors.append("relations.py defines no relation_* functions")
    if not isinstance(expected, dict) or not expected:
        errors.append("relations.py lacks non-empty EXPECTED_KIND map")
        return
    if set(expected) != funcs:
        missing = sorted(funcs - set(expected))
        extra = sorted(set(expected) - funcs)
        if missing:
            errors.append("EXPECTED_KIND missing relations: " + ", ".join(missing))
        if extra:
            errors.append("EXPECTED_KIND names unknown relations: " + ", ".join(extra))
    bad_kinds = sorted(f"{k}:{v}" for k, v in expected.items()
                       if v not in ("invariant", "delta"))
    if bad_kinds:
        errors.append("invalid relation kinds: " + ", ".join(bad_kinds))


def _lint_corpus(task_dir: Path, task: dict, errors: list[str]) -> None:
    corpus_path = task_dir / "corpus.json"
    if task.get("corpus") is None and not corpus_path.exists():
        return
    if not corpus_path.is_file():
        errors.append("corpus declared but corpus.json is missing")
        return
    try:
        spec = json.loads(corpus_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"corpus.json unreadable: {exc}")
        return
    golden = task_dir / "corpus.golden.json"
    if not golden.is_file():
        errors.append("corpus.json present without corpus.golden.json")
        return
    try:
        data = json.loads(golden.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"corpus.golden.json unreadable: {exc}")
        return
    if not isinstance(data, dict):
        errors.append("corpus.golden.json must be a JSON object")
        return
    if data.get("spec") != spec:
        errors.append("corpus.golden.json spec differs from corpus.json")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("corpus.golden.json has no recorded cases")


def _resolve_task_repo(task: dict) -> Path | None:
    raw = str(task.get("repo") or "").strip()
    if not raw:
        return None
    rp = Path(raw)
    if not rp.is_absolute():
        cands = [ROOT / rp, ROOT.parent / rp]
        rp = next((c for c in cands if c.exists()), cands[0])
    return rp


def _lint_import_export_closure(task_dir: Path, task: dict,
                                errors: list[str], warnings: list[str]) -> None:
    """Generic repo/phase/import/export closure checks when the repo exists."""
    required = [str(x).replace("\\", "/").lstrip("/")
                for x in (task.get("required_files") or [])
                if isinstance(x, str) and x.strip()]
    phases = [p for p in (task.get("phases") or []) if isinstance(p, dict)]
    phase_files = {str(f).replace("\\", "/").lstrip("/")
                   for p in phases for f in (p.get("files") or [])
                   if isinstance(f, str) and str(f).strip()}
    declared_targets = set(required) | phase_files
    package = str(task.get("package") or "").strip().replace("\\", "/").strip("/")
    repo = _resolve_task_repo(task)
    if str(task.get("repo") or "").strip() and (repo is None or not repo.is_dir()):
        errors.append(f"repo path not found: {task.get('repo')!r}")
        return
    for rel in required:
        if rel in phase_files:
            continue
        existing = False
        if repo is not None:
            try:
                existing = (repo / rel).is_file()
            except OSError:
                existing = False
        if existing:
            warnings.append(
                f"required file {rel} is not directly owned by any phase file list")
        else:
            errors.append(
                f"required new file {rel} is not owned by any phase file list")
    if repo is not None:
        if package and not (repo / package).is_dir():
            if not any(rel.startswith(package + "/") for rel in declared_targets):
                errors.append(
                    f"package {package!r} absent from repo and no declared target under it")
        for p in phases:
            pid = p.get("id")
            for raw in p.get("files") or []:
                rel = str(raw).replace("\\", "/").lstrip("/")
                if not rel:
                    continue
                if not (repo / rel).is_file() and rel not in required:
                    errors.append(
                        f"phase {pid} file {rel} is neither in the task repo nor "
                        "declared in required_files")
        # Existing Python files referenced by the task must at least compile.
        for rel in sorted(declared_targets):
            if not rel.endswith(".py"):
                continue
            pth = repo / rel
            if not pth.is_file():
                continue
            try:
                compile(pth.read_text(encoding="utf-8", errors="replace"),
                        rel, "exec")
            except (OSError, SyntaxError) as exc:
                errors.append(f"task source {rel} does not compile: {exc}")
    # Visible tests importing the task package must target an existing repo
    # module or a declared/new target path (import/export closure).
    vis = task_dir / "visible"
    if package and vis.is_dir():
        for tf in sorted(vis.rglob("*.py")):
            try:
                tree = ast.parse(tf.read_text(encoding="utf-8", errors="replace"))
            except (OSError, SyntaxError):
                continue
            mods: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == package:
                            mods.append(alias.name)
                elif (isinstance(node, ast.ImportFrom) and node.level == 0
                      and node.module
                      and node.module.split(".")[0] == package):
                    mods.append(node.module)
            for modname in sorted(set(mods)):
                rel = modname.replace(".", "/")
                exists = False
                if repo is not None:
                    exists = ((repo / (rel + ".py")).is_file()
                              or (repo / rel / "__init__.py").is_file())
                if not exists and not (
                        (rel + ".py") in declared_targets
                        or (rel + "/__init__.py") in declared_targets):
                    errors.append(
                        f"visible test {tf.name} imports {modname} which is "
                        "neither in the repo nor a declared task target")
    # Package export closure: specs that require re-exports/__init__ changes
    # must declare the package __init__.py as an editable target.
    spec_text = "\n".join(str(x) for x in (task.get("spec") or []))
    if package and re.search(r"__init__\.py|re-export|reexport", spec_text,
                             re.I):
        init_rel = f"{package}/__init__.py"
        if init_rel not in declared_targets:
            errors.append(
                f"spec requires package exports/__init__.py but {init_rel} is "
                "not in required_files or any phase files")
    # Phase/spec ownership closure: every explicit "Phase N:" spec tag should
    # correspond to a declared phase id (and each phase should have a goal).
    phase_ids = {str(p.get("id")) for p in phases if p.get("id") is not None}
    for line in (task.get("spec") or []):
        m = re.match(r"^\s*(?:[-*]\s*)?Phase\s+([A-Za-z0-9_]+)\s*:",
                     str(line), re.I)
        if m and phase_ids and m.group(1) not in phase_ids:
            errors.append(
                f"spec references Phase {m.group(1)} which is not a declared phase id")


def lint_task_bundle(task_dir: str | Path) -> dict:
    task_dir = Path(task_dir)
    errors: list[str] = []
    warnings: list[str] = []
    task_json = task_dir / "task.json"
    task: dict = {}
    if not task_json.is_file():
        return {"name": task_dir.name, "ok": False,
                "errors": ["task.json is missing"], "warnings": []}
    try:
        task = json.loads(task_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"name": task_dir.name, "ok": False,
                "errors": [f"task.json unreadable: {exc}"], "warnings": []}
    if not isinstance(task, dict):
        return {"name": task_dir.name, "ok": False,
                "errors": ["task.json must be a JSON object"], "warnings": []}

    for key in ("id", "title", "spec", "phases", "required_files"):
        if key not in task:
            errors.append(f"task.json missing required key: {key}")
    if str(task.get("id") or "") != task_dir.name:
        errors.append(f"task id {task.get('id')!r} does not match directory {task_dir.name!r}")
    spec = task.get("spec")
    if not isinstance(spec, list) or not spec:
        errors.append("spec must be a non-empty list")
    req = task.get("required_files")
    if not isinstance(req, list) or not req:
        errors.append("required_files must be a non-empty list")
    else:
        for rel in req:
            if not isinstance(rel, str) or not _safe_rel(rel):
                errors.append(f"unsafe or invalid required_files entry: {rel!r}")

    phases = task.get("phases")
    phase_ids: list = []
    if not isinstance(phases, list) or not phases:
        errors.append("phases must be a non-empty list")
        phases = []
    seen_ids = set()
    dep_map: dict[str, list] = {}
    for i, ph in enumerate(phases):
        if not isinstance(ph, dict):
            errors.append(f"phase[{i}] must be an object")
            continue
        pid = ph.get("id")
        if pid is None:
            errors.append(f"phase[{i}] missing id")
            continue
        if str(pid) in seen_ids:
            errors.append(f"duplicate phase id: {pid!r}")
        seen_ids.add(str(pid))
        phase_ids.append(pid)
        if not str(ph.get("goal") or "").strip():
            errors.append(f"phase {pid} missing goal")
        files = ph.get("files")
        if not isinstance(files, list) or not files:
            errors.append(f"phase {pid} has no files list")
        else:
            for rel in files:
                if not isinstance(rel, str) or not _safe_rel(rel):
                    errors.append(f"phase {pid} unsafe/invalid file: {rel!r}")
        deps = ph.get("depends_on")
        if deps is None:
            deps = []
        if not isinstance(deps, list):
            errors.append(f"phase {pid} depends_on must be a list")
            deps = []
        dep_map[str(pid)] = deps
    # dependency references and cycles
    for pid, deps in dep_map.items():
        for dep in deps:
            if str(dep) not in seen_ids:
                errors.append(f"phase {pid} depends_on unknown phase {dep!r}")
            if str(dep) == str(pid):
                errors.append(f"phase {pid} depends on itself")
    visiting: set[str] = set()
    done: set[str] = set()

    def _visit(pid: str) -> bool:
        if pid in done:
            return False
        if pid in visiting:
            return True
        visiting.add(pid)
        for dep in dep_map.get(pid, []):
            if str(dep) in seen_ids and _visit(str(dep)):
                return True
        visiting.remove(pid)
        done.add(pid)
        return False

    if any(_visit(str(pid)) for pid in seen_ids):
        errors.append("phase depends_on graph contains a cycle")

    # test/asset directories
    for kind, flag_key in (("visible", "visible"), ("hidden", "hidden")):
        d = task_dir / kind
        if task.get(flag_key) or d.exists():
            if not d.is_dir():
                errors.append(f"{kind}/ directory missing")
            else:
                py = list(d.rglob("*.py"))
                if not py:
                    errors.append(f"{kind}/ contains no .py tests")
    ref_dir = task_dir / "reference"
    if task.get("reference") or ref_dir.exists():
        if not ref_dir.is_dir():
            errors.append("reference/ directory missing")
        elif not any(p.is_file() for p in ref_dir.rglob("*")
                     if "__pycache__" not in p.parts):
            errors.append("reference/ directory is empty")

    # phase test maps: values may be workspace paths, keys must be phase ids
    pt = task.get("phase_tests")
    if pt is not None:
        if not isinstance(pt, list) or not all(isinstance(x, str) and x.strip() for x in pt):
            errors.append("phase_tests must be a list of non-empty strings")
    ptbp = task.get("phase_tests_by_phase")
    if ptbp is not None:
        if not isinstance(ptbp, dict):
            errors.append("phase_tests_by_phase must be an object")
        else:
            for k, vals in ptbp.items():
                if str(k) not in seen_ids:
                    errors.append(f"phase_tests_by_phase unknown phase {k!r}")
                if not isinstance(vals, list) or not all(
                        isinstance(x, str) and x.strip() for x in vals):
                    errors.append(f"phase_tests_by_phase[{k}] must be a list of strings")
    pht = task.get("phase_hidden_tests")
    if pht is not None:
        if not isinstance(pht, dict):
            errors.append("phase_hidden_tests must be an object")
        else:
            for k, vals in pht.items():
                if str(k) not in seen_ids:
                    errors.append(f"phase_hidden_tests unknown phase {k!r}")
                if not isinstance(vals, list) or not vals:
                    errors.append(f"phase_hidden_tests[{k}] must be a non-empty list")
                    continue
                for rel in vals:
                    if not isinstance(rel, str) or not _safe_rel(rel):
                        errors.append(f"phase_hidden_tests[{k}] invalid path {rel!r}")
                        continue
                    if not (task_dir / rel).is_file():
                        # task runner matches by suffix under hidden/
                        if not list((task_dir / "hidden").rglob(Path(rel).name)):
                            errors.append(
                                f"phase_hidden_tests[{k}] missing file: {rel}")

    _lint_relations(task_dir, task, errors)
    _lint_corpus(task_dir, task, errors)
    _lint_import_export_closure(task_dir, task, errors, warnings)
    return {"name": task_dir.name, "ok": not errors, "errors": errors,
            "warnings": warnings}


def lint_all(root: str | Path = None) -> dict:
    root_dir = Path(root) if root is not None else ROOT / "buildchain" / "longscope"
    results = []
    if not root_dir.is_dir():
        return {"ok": False, "root": str(root_dir), "tasks": [],
                "errors": [f"task root missing: {root_dir}"]}
    for td in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        if not (td / "task.json").is_file():
            continue
        results.append(lint_task_bundle(td))
    return {
        "ok": bool(results) and all(r["ok"] for r in results),
        "root": str(root_dir),
        "tasks": results,
        "errors": [f"{r['name']}: {e}" for r in results for e in r["errors"]],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=None,
                    help="task bundle root (default: buildchain/longscope)")
    ap.add_argument("--task", action="append", default=[],
                    help="specific task directory name(s) under root")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else ROOT / "buildchain" / "longscope"
    if args.task:
        results = [lint_task_bundle(root / t) for t in args.task]
        report = {"ok": all(r["ok"] for r in results), "root": str(root),
                  "tasks": results,
                  "errors": [f"{r['name']}: {e}" for r in results for e in r["errors"]]}
    else:
        report = lint_all(root)
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
