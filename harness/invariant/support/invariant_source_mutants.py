"""Deterministic source-mutant evaluation (experimental pipeline candidate).

Independent of model-authored mutants and hidden gold mutants: applies a fixed
catalogue of minimal source-level mutations to the target module, compiles
them, and evaluates how many a generated suite catches.  Can be used (a) as an
observable in-loop adequacy metric and (b) as a repair target: ask the model
for tests that pass the reference and kill surviving mutants.

Generic operator classes include default, boundary, branch, boolop, constant,
call, normalization, return, error, state, order, alias, and validation.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path

import invariant_tests as it
import invariant_adversarial_repair as ar

from .source_mutant_operators import (
    BOUNDARY_SHIFT,
    FLIP,
    MUTATION_CLASS_ORDER,
    alternative_literal as _alternative_literal,
    generate_mutants as _generate_mutants,
    infer_mutation_class as _infer_mutation_class,
    mutate_span as _mutate_span,
    scope_excluded_nodes as _scope_excluded_nodes,
    span_offsets as _span_offsets,
    target_scope_names as _target_scope_names,
)

_SMOKE_DEFAULT_MAX_MUTANTS = 12
_SMOKE_ON_VALUES = {"1", "true", "yes", "on", "smoke", "eval", "evaluate"}
_SMOKE_REPAIR_VALUES = {"repair", "fix", "repair_smoke"}
_KILL_MATRIX_MAX_ROWS = 64
_KILL_MATRIX_MAX_TESTS = 16
_ROW_KILLER_TEST_LIMIT = 16


def source_mutation_smoke_mode(env: dict | None = None) -> str:
    """Resolve the optional source-mutation smoke mode from env.

    ``off`` (default), ``smoke`` (report-only) or ``repair`` (evaluate and
    request tests that kill surviving public-source mutants).
    """
    src = os.environ if env is None else env
    raw = str(src.get("INVARIANT_SOURCE_MUTATION_SMOKE", "") or "").strip().lower()
    if raw in _SMOKE_REPAIR_VALUES:
        return "repair"
    if raw in _SMOKE_ON_VALUES:
        return "smoke"
    return "off"


def source_mutation_smoke_max_mutants(env: dict | None = None) -> int:
    src = os.environ if env is None else env
    raw = str(src.get("INVARIANT_SOURCE_MUTATION_SMOKE_MAX", "") or "").strip()
    try:
        value = int(raw) if raw else _SMOKE_DEFAULT_MAX_MUTANTS
    except (TypeError, ValueError):
        value = _SMOKE_DEFAULT_MAX_MUTANTS
    return max(1, min(64, value))


def generate_source_mutants(src: str, *, max_mutants: int = 24,
                            target_symbols: object = None,
                            path: str = "") -> list[dict]:
    """Deterministic source mutations (small, compile-verified, diverse)."""
    return _generate_mutants(
        src, max_mutants=max_mutants, target_symbols=target_symbols,
        path=path)


def _inv_target_symbols(inv: dict) -> set[str]:
    target = str((inv or {}).get("target") or "").strip()
    if not target:
        return set()
    if ":" in target:
        symbol = target.split(":", 1)[1].strip()
        return {symbol} if symbol else set()
    # A path/module target without a symbol: use all public top-level
    # callables/classes of that module rather than a bogus scope name.
    return set()


def _infra_failure_kind(result: object) -> str:
    """Classify timeout/import/collection/internal runner failures as infra."""
    if isinstance(result, dict):
        text = str(result.get("tail") or "")
        rc = result.get("rc")
    else:
        text = str(result or "")
        rc = None
    if re.search(r"\btimeout\b|\btimed?\s*out\b", text, re.I):
        return "timeout"
    if it.is_import_error(text):
        return "import"
    if re.search(r"error collecting|errors during collection|"
                 r"collection error", text, re.I):
        return "collection"
    if isinstance(rc, int) and rc not in (0, 1):
        return "collection" if rc == 5 else "infra"
    if rc is None and re.search(r"\berror:", text, re.I):
        return "infra"
    return ""


def _build_kill_matrix(rows: list[dict]) -> list[dict]:
    matrix: list[dict] = []
    for idx, row in enumerate(rows[:_KILL_MATRIX_MAX_ROWS]):
        killers = [
            str(x) for x in list(row.get("killer_tests") or [])
            [:_KILL_MATRIX_MAX_TESTS]
        ]
        matrix.append({
            "index": idx,
            "description": str(row.get("description") or ""),
            "mutation_class": str(row.get("mutation_class") or "other"),
            "path": str(row.get("path") or ""),
            "valid": bool(row.get("valid")),
            "caught": bool(row.get("caught")),
            "outcome": str(row.get("outcome") or ""),
            "killer_tests": killers,
        })
    return matrix


def _evaluation_payload(rows: list[dict], *, score: float | None) -> dict:
    valid_rows = [r for r in rows if bool(r.get("valid"))]
    caught_rows = [r for r in valid_rows if bool(r.get("caught"))]
    classes = sorted({str(r.get("mutation_class") or "other") for r in rows})
    by_class = {cls: 0 for cls in classes}
    valid_by_class = {cls: 0 for cls in classes}
    caught_by_class = {cls: 0 for cls in classes}
    survivors_by_class: dict[str, list[str]] = {}
    for row in rows:
        cls = str(row.get("mutation_class") or "other")
        by_class[cls] = by_class.get(cls, 0) + 1
        if bool(row.get("valid")):
            valid_by_class[cls] = valid_by_class.get(cls, 0) + 1
            if bool(row.get("caught")):
                caught_by_class[cls] = caught_by_class.get(cls, 0) + 1
            else:
                survivors_by_class.setdefault(cls, []).append(
                    str(row.get("description") or ""))
    class_kill_ratio = {
        cls: round(caught_by_class[cls] / valid_by_class[cls], 3)
        if valid_by_class[cls] else 0.0
        for cls in classes
    }
    resolved_score = score
    if resolved_score is None and rows:
        resolved_score = round(len(caught_rows) / len(valid_rows), 3) \
            if valid_rows else 0.0
    return {
        "valid": len(valid_rows),
        "caught": len(caught_rows),
        "score": resolved_score,
        "survivors": [
            str(r.get("description") or "") for r in valid_rows
            if not bool(r.get("caught"))
        ],
        "mutants": rows,
        "by_class": by_class,
        "valid_by_class": valid_by_class,
        "caught_by_class": caught_by_class,
        "class_kill_ratio": class_kill_ratio,
        "survivors_by_class": survivors_by_class,
        "kill_matrix": _build_kill_matrix(rows),
        "infra": sum(1 for r in rows
                     if str(r.get("outcome") or "") == "infra"),
    }


def _empty_evaluation(score: float | None) -> dict:
    return _evaluation_payload([], score=score)


def evaluate_source_mutants(inv: dict, tests: list[dict], ws_src: Path,
                            mutants: list[dict] | None = None,
                            *, max_mutants: int = 24, work_root: Path | None = None,
                            pytest_timeout: float = 30,
                            target_symbols: object = None,
                            batch_tests: bool = True) -> dict:
    targets = it.target_files(inv, ws_src)
    if not targets:
        return _empty_evaluation(None)
    target_rels = [t.relative_to(ws_src).as_posix() for t in targets]
    originals = {
        t.relative_to(ws_src).as_posix():
            t.read_text(encoding="utf-8", errors="replace")
        for t in targets}
    if mutants is None:
        symbols = target_symbols if target_symbols is not None \
            else _inv_target_symbols(inv)
        per_target = max(1, int(max_mutants) // max(1, len(targets)))
        mutants = []
        for rel in target_rels:
            mutants.extend(generate_source_mutants(
                originals[rel], max_mutants=per_target,
                target_symbols=symbols, path=rel))
        mutants = mutants[:max(1, int(max_mutants))]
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
        good: list[tuple[str, Path]] = []
        for k, t in enumerate(norm_tests):
            if it.ast_problems(t["code"]):
                continue
            f = td / f"test_smut_{k}.py"
            f.write_text(t["code"], encoding="utf-8")
            r = it.run_pytest(scratch, f, pytest_timeout)
            if r.get("ok"):
                label = str(t.get("name") or f"test_{k}")
                good.append((label, f))
        if not good:
            return _empty_evaluation(0.0)
        good_dir = scratch / "smut_good"
        good_dir.mkdir(parents=True, exist_ok=True)
        for k, (_label, f) in enumerate(good):
            (good_dir / f"test_good_{k}.py").write_text(
                f.read_text(encoding="utf-8"), encoding="utf-8")
        if batch_tests:
            ref = it.run_pytest(scratch, good_dir, pytest_timeout)
            if not ref.get("ok"):
                batch_tests = False
        rows: list[dict] = []
        for m in mutants:
            rel = str(m.get("path") or target_rels[0])
            if rel not in originals:
                rel = target_rels[0]
            target = scratch / rel
            original = originals[rel]
            target.write_text(m["source"], encoding="utf-8")
            for pyc in scratch.glob("**/__pycache__"):
                shutil.rmtree(pyc, ignore_errors=True)
            caught = False
            valid = True
            infra_kind = ""
            killer_tests: list[str] = []
            try:
                if batch_tests:
                    r = it.run_pytest(scratch, good_dir, pytest_timeout)
                    infra_kind = _infra_failure_kind(r)
                    if infra_kind:
                        valid = False
                    elif not r.get("ok"):
                        caught = True
                else:
                    for label, f in good:
                        r = it.run_pytest(scratch, f, pytest_timeout)
                        infra_kind = _infra_failure_kind(r)
                        if infra_kind:
                            valid = False
                            break
                        if not r.get("ok"):
                            caught = True
                            killer_tests.append(label)
            finally:
                target.write_text(original, encoding="utf-8")
            if valid:
                outcome = "caught" if caught else "survived"
            else:
                outcome = "infra"
            operation = m.get("operation")
            row = {
                "description": str(m.get("description") or ""),
                "operation": operation,
                "mutation_class": _infer_mutation_class(m),
                "operator": str(m.get("operator") or operation or ""),
                "path": rel,
                "valid": bool(valid),
                "caught": bool(valid and caught),
                "outcome": outcome,
                "killer_tests": killer_tests[:_ROW_KILLER_TEST_LIMIT],
            }
            if infra_kind:
                row["infra_kind"] = infra_kind
            rows.append(row)
        payload = _evaluation_payload(rows, score=None)
        return payload
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def run_source_mutation_smoke(inv: dict, tests: list[dict], ws_src: Path,
                              *, mode: str | None = None,
                              max_mutants: int | None = None,
                              work_root: Path | None = None,
                              pytest_timeout: float = 30,
                              chat_fn=None, repair_rounds: int = 1,
                              n_predict: int = 2000,
                              added_validator=None) -> dict:
    """Optional public-source mutation smoke test.

    The smoke is derived only from the source file visible in the current
    non-blind generation workspace.  ``smoke`` mode reports a score and
    surviving mutants without modifying tests; ``repair`` mode may ask for
    tests that kill survivors using :func:`repair_with_source_mutants`.
    """
    resolved_mode = mode if mode is not None \
        else source_mutation_smoke_mode()
    resolved_mode = str(resolved_mode or "").strip().lower()
    if resolved_mode in ("0", "off", "false", "no", ""):
        return {"enabled": False, "mode": "off", "tests": list(tests)}
    normalize = "repair" if resolved_mode in _SMOKE_REPAIR_VALUES else "smoke"
    limit = int(max_mutants if max_mutants is not None
                else source_mutation_smoke_max_mutants())
    limit = max(1, min(64, limit))
    current_tests = [dict(t) for t in tests if isinstance(t, dict)]
    out: dict = {"enabled": True, "mode": normalize, "tests": current_tests}
    try:
        targets = it.target_files(inv, ws_src)
        if not targets:
            out["skipped"] = "no target"
            return out
        symbols = _inv_target_symbols(inv)
        ev = evaluate_source_mutants(
            inv, current_tests, ws_src, max_mutants=limit,
            work_root=work_root, pytest_timeout=pytest_timeout,
            target_symbols=symbols)
        rows = list(ev.get("mutants") or [])
        operations: dict[str, int] = {}
        for row in rows:
            op = str(row.get("operation") or "other")
            operations[op] = operations.get(op, 0) + 1
        out.update({
            "valid": int(ev.get("valid") or 0),
            "caught": int(ev.get("caught") or 0),
            "score": ev.get("score"),
            "survivors": list(ev.get("survivors") or []),
            "operations": operations,
            "mutants": rows,
            "by_class": dict(ev.get("by_class") or {}),
            "valid_by_class": dict(ev.get("valid_by_class") or {}),
            "caught_by_class": dict(ev.get("caught_by_class") or {}),
            "class_kill_ratio": dict(ev.get("class_kill_ratio") or {}),
            "survivors_by_class": dict(ev.get("survivors_by_class") or {}),
            "kill_matrix": list(ev.get("kill_matrix") or []),
            "infra": int(ev.get("infra") or 0),
        })
        if normalize == "repair" and out["survivors"]:
            if chat_fn is None:
                out["repair"] = {"skipped": "no chat_fn"}
            else:
                rr = repair_with_source_mutants(
                    chat_fn, inv, current_tests, ws_src,
                    work_root=work_root, max_mutants=limit,
                    rounds=repair_rounds, n_predict=n_predict,
                    target_symbols=symbols)
                repaired = list(rr.get("tests") or current_tests)
                added = int(rr.get("added") or 0)
                repair_meta = {
                    "added": added,
                    "history": list(rr.get("history") or []),
                }
                if added > 0:
                    valid_added = True
                    blocking: list[object] = []
                    try:
                        from . import pytest_static as _ps
                        ps_res = _ps.pytest_static_problems(repaired)
                        if not ps_res.get("ok"):
                            valid_added = False
                            blocking.extend(ps_res.get("blocking") or [])
                    except (ImportError, ValueError, TypeError, KeyError):
                        pass
                    if callable(added_validator):
                        try:
                            v = added_validator(repaired)
                        except (ValueError, TypeError, KeyError,
                                RuntimeError) as exc:
                            v = {"ok": False,
                                 "error": f"{type(exc).__name__}: {exc}"}
                        if isinstance(v, dict) and v.get("ok") is False:
                            valid_added = False
                            blocking.extend(v.get("blocking") or [])
                    if not valid_added:
                        repair_meta["validator_rejected"] = blocking[:4]
                        repaired = current_tests
                        added = 0
                out["tests"] = repaired
                out["repair"] = repair_meta
                if added > 0:
                    post = evaluate_source_mutants(
                        inv, repaired, ws_src, max_mutants=limit,
                        work_root=work_root, pytest_timeout=pytest_timeout,
                        target_symbols=symbols)
                    out["post_valid"] = int(post.get("valid") or 0)
                    out["post_caught"] = int(post.get("caught") or 0)
                    out["post_score"] = post.get("score")
                    out["post_survivors"] = list(
                        post.get("survivors") or [])
                    out["post_by_class"] = dict(
                        post.get("by_class") or {})
                    out["post_valid_by_class"] = dict(
                        post.get("valid_by_class") or {})
                    out["post_caught_by_class"] = dict(
                        post.get("caught_by_class") or {})
                    out["post_class_kill_ratio"] = dict(
                        post.get("class_kill_ratio") or {})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ImportError) as exc:  # optional smoke must never break generation
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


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
                               n_predict: int = 2400,
                               target_symbols: object = None) -> dict:
    """Evaluate deterministic mutants, ask for tests targeting survivors."""
    cur = list(tests)
    history: list[dict] = []
    targets = it.target_files(inv, ws)
    if not targets:
        return {"tests": cur, "history": [{"skipped": "no target"}], "added": 0}
    symbols = target_symbols if target_symbols is not None \
        else _inv_target_symbols(inv)
    per_target = max(1, int(max_mutants) // max(1, len(targets)))
    mutants: list[dict] = []
    for target in targets:
        rel = target.relative_to(ws).as_posix()
        src = target.read_text(encoding="utf-8", errors="replace")
        mutants.extend(generate_source_mutants(
            src, max_mutants=per_target, target_symbols=symbols, path=rel))
    mutants = mutants[:max_mutants]
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_smutrep_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        before_n = len(cur)
        for k in range(max(0, int(rounds))):
            ev = evaluate_source_mutants(
                inv, cur, ws, mutants, work_root=root,
                target_symbols=symbols)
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
                    one = evaluate_source_mutants(
                        inv, [nt_norm], ws, [sm], work_root=root,
                        target_symbols=symbols)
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
