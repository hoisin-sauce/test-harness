"""Deterministic source-mutant evaluation (experimental pipeline candidate).

Independent of model-authored mutants and hidden gold mutants: applies a fixed
catalogue of minimal source-level mutations to the target module, compiles
them, and evaluates how many a generated suite catches.  Can be used (a) as an
observable in-loop adequacy metric and (b) as a repair target: ask the model
for tests that pass the reference and kill surviving mutants.

Operators: comparison flip, if-test negation/force True/force False, numeric
constant +1, boolean constant flip, `not` removal, drop `.strip()` /
`.lower()` calls.
"""
from __future__ import annotations

import ast
import copy
import shutil
import tempfile
from pathlib import Path

import invariant_tests as it
import invariant_adversarial_repair as ar


def _span_offsets(src: str, node: ast.AST) -> tuple[int, int] | None:
    try:
        lines = src.splitlines(keepends=True)
        start = sum(len(x) for x in lines[:node.lineno - 1]) + node.col_offset
        end = sum(len(x) for x in lines[:node.end_lineno - 1]) + node.end_col_offset
        return start, end
    except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
        return None


FLIP = {
    ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.GtE: ast.Lt, ast.Lt: ast.GtE,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn,
    ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}


def _mutate_span(src: str, node: ast.AST, replacement: str, desc: str) -> dict | None:
    offs = _span_offsets(src, node)
    if offs is None:
        return None
    s, e = offs
    new = src[:s] + replacement + src[e:]
    try:
        compile(new, "<mutant>", "exec")
    except SyntaxError:
        return None
    if new == src:
        return None
    return {"description": f"{desc} at line {getattr(node, 'lineno', 0)}",
            "operation": desc, "source": new}


def generate_source_mutants(src: str, *, max_mutants: int = 24) -> list[dict]:
    """Deterministic source mutations (small, compile-verified)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out: list[dict] = []
    seen: set[str] = set()

    def add(m):
        if m and m["source"] not in seen:
            seen.add(m["source"])
            out.append(m)

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            old = ast.get_source_segment(src, node)
            try:
                flip = FLIP.get(type(node.ops[0]))
                if flip is not None:
                    repl = ast.unparse(ast.Compare(
                        left=node.left, ops=[flip()],
                        comparators=node.comparators))
                    add(_mutate_span(src, node, repl,
                                     f"flip comparison ({old} -> {repl})"))
            except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
                pass
        elif isinstance(node, ast.If):
            old = ast.get_source_segment(src, node.test)
            if old:
                add(_mutate_span(src, node.test, f"not ({old})",
                                 f"negate if condition ({old})"))
                add(_mutate_span(src, node.test, "True",
                                 f"force if condition True ({old})"))
                add(_mutate_span(src, node.test, "False",
                                 f"force if condition False ({old})"))
        elif isinstance(node, ast.BoolOp):
            old = ast.get_source_segment(src, node)
            if old:
                repl = (" or " if isinstance(node.op, ast.And) else " and ").join(
                    ast.unparse(v) for v in node.values)
                add(_mutate_span(src, node, repl, f"swap and/or ({old})"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            old = ast.get_source_segment(src, node)
            operand = ast.get_source_segment(src, node.operand)
            if old and operand:
                add(_mutate_span(src, node, operand, f"remove not ({old})"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            add(_mutate_span(src, node, "not " + repr(node.value).lower()
                             if False else ("False" if node.value else "True"),
                             f"flip boolean constant {node.value}"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            add(_mutate_span(src, node, repr(node.value + 1),
                             f"bump numeric constant {node.value}"))
    # text-level method drops (string normalization classes)
    for method in ("strip", "lower", "upper"):
        pattern = f".{method}()"
        start = 0
        while len(out) < max_mutants:
            i = src.find(pattern, start)
            if i < 0:
                break
            new = src[:i] + src[i + len(pattern):]
            try:
                compile(new, "<mutant>", "exec")
                add({"description": f"drop .{method}() call", "operation": f"drop .{method}()",
                     "source": new})
            except SyntaxError:
                pass
            start = i + 1
    return out[:max_mutants]


def evaluate_source_mutants(inv: dict, tests: list[dict], ws_src: Path,
                            mutants: list[dict] | None = None,
                            *, max_mutants: int = 24, work_root: Path | None = None,
                            pytest_timeout: float = 30) -> dict:
    targets = it.target_files(inv, ws_src)
    if not targets:
        return {"valid": 0, "caught": 0, "score": None, "survivors": [], "mutants": []}
    rel = targets[0].relative_to(ws_src).as_posix()
    src = targets[0].read_text(encoding="utf-8", errors="replace")
    if mutants is None:
        mutants = generate_source_mutants(src, max_mutants=max_mutants)
    norm_tests = [dict(t, code=it.normalize_test_imports(str(t.get("code") or ""), inv, ws_src))
                  for t in tests if isinstance(t, dict)]
    keep = work_root is not None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_smut_"))
    root.mkdir(parents=True, exist_ok=True)
    scratch = root / f"smut_{inv.get('id', 'inv')}"
    try:
        it._copy_workspace(ws_src, scratch)
        td = scratch / "smut_tests"
        td.mkdir(parents=True, exist_ok=True)
        good = []
        for k, t in enumerate(norm_tests):
            if it.ast_problems(t["code"]):
                continue
            f = td / f"test_smut_{k}.py"
            f.write_text(t["code"], encoding="utf-8")
            r = it.run_pytest(scratch, f, pytest_timeout)
            if r.get("ok"):
                good.append(f)
        if not good:
            return {"valid": 0, "caught": 0, "score": 0.0, "survivors": [],
                    "mutants": []}
        target = scratch / rel
        rows = []
        for m in mutants:
            target.write_text(m["source"], encoding="utf-8")
            for pyc in scratch.glob("**/__pycache__"):
                shutil.rmtree(pyc, ignore_errors=True)
            caught = False
            valid = True
            for f in good:
                r = it.run_pytest(scratch, f, pytest_timeout)
                if it.is_import_error(str(r.get("tail") or "")):
                    valid = False
                    break
                if not r.get("ok"):
                    caught = True
            rows.append({"description": m["description"],
                         "operation": m.get("operation"), "valid": valid,
                         "caught": bool(valid and caught)})
        valid_rows = [r for r in rows if r["valid"]]
        caught = [r for r in valid_rows if r["caught"]]
        return {
            "valid": len(valid_rows), "caught": len(caught),
            "score": round(len(caught) / len(valid_rows), 3) if valid_rows else 0.0,
            "survivors": [r["description"] for r in valid_rows if not r["caught"]],
            "mutants": rows,
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def build_mutant_repair_prompt(inv: dict, tests: list[dict],
                               survivors: list[str], ws: Path) -> list[dict]:
    existing = "\n".join(f"- {t.get('name')}" for t in tests if isinstance(t, dict))
    targets = it.target_files(inv, ws)
    src = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                      for p in targets)
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n\n"
            f"TARGET SOURCE:\n{src}\n\n"
            f"EXISTING TESTS (keep unchanged):\n{existing}\n\n"
            "These deterministic source mutations SURVIVED the tests (both "
            "mutants compile and behave differently but all existing tests "
            "still pass). Add new standalone tests that pass on the reference "
            "and fail under these mutations:\n"
            + "\n".join(f"- {s}" for s in survivors)
            + "\n\nReply with ONLY JSON tests now.")
    return [{"role": "system", "content": ar.ADV_REPAIR_SYS},
            {"role": "user", "content": user}]


def repair_with_source_mutants(chat_fn, inv: dict, tests: list[dict], ws: Path,
                               work_root: Path | None = None, *,
                               max_mutants: int = 24, rounds: int = 1,
                               n_predict: int = 2400) -> dict:
    """Evaluate deterministic mutants, ask for tests targeting survivors."""
    cur = list(tests)
    history: list[dict] = []
    targets = it.target_files(inv, ws)
    if not targets:
        return {"tests": cur, "history": [{"skipped": "no target"}], "added": 0}
    src = targets[0].read_text(encoding="utf-8", errors="replace")
    mutants = generate_source_mutants(src, max_mutants=max_mutants)
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_smutrep_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        before_n = len(cur)
        for k in range(max(0, int(rounds))):
            ev = evaluate_source_mutants(inv, cur, ws, mutants, work_root=root)
            history.append({"round": k, "score": ev["score"],
                            "valid": ev["valid"], "caught": ev["caught"],
                            "survivors": len(ev["survivors"])})
            if not ev["survivors"]:
                break
            msgs = build_mutant_repair_prompt(inv, cur, ev["survivors"][:6], ws)
            res = chat_fn(msgs, int(n_predict))
            parsed = it.parse_generation(res.get("content") or "")
            if not parsed:
                history[-1]["repair"] = "unparsed"
                break
            # accept a proposed test only if it passes reference and fails >=1
            # surviving mutant (verified via evaluate_source_mutants logic)
            survivor_srcs = [m for m in mutants
                             if m["description"] in set(ev["survivors"][:6])]
            accepted = []
            for nt in parsed["tests"]:
                code = it.normalize_test_imports(str(nt.get("code") or ""), inv, ws)
                if it.ast_problems(code):
                    continue
                nt_norm = dict(nt, code=code)
                killed = False
                for sm in survivor_srcs:
                    one = evaluate_source_mutants(inv, [nt_norm], ws, [sm],
                                                  work_root=root)
                    # evaluate filters baseline; caught=1 means test failed mutant
                    if one.get("caught", 0) >= 1 and one.get("valid", 0) >= 1:
                        killed = True
                        break
                if killed:
                    accepted.append({"name": nt.get("name") or f"test_mut_{len(accepted)}",
                                     "kind": nt.get("kind") or "positive",
                                     "code": code})
            if accepted:
                cur.extend(accepted)
                history[-1]["repair"] = f"added {len(accepted)} test(s)"
                break
            history[-1]["repair"] = "no accepted tests"
            break
        return {"tests": cur, "history": history, "added": len(cur) - before_n}
    finally:
        if work_root is None:
            shutil.rmtree(root, ignore_errors=True)
