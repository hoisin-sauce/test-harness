"""Workspace execution, generation repair, mutation validation and reporting."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import (
    COPY_IGNORE,
    COVERAGE_TIMEOUT_S,
    DEFAULT_FANOUT,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_MIN_MUTATION_SCORE,
    DEFAULT_TESTS_PER_INVARIANT,
    MAX_REPAIR_FAILURES,
    N_PREDICT,
    PYTEST_TIMEOUT_S,
)
from .prompts import (
    IMPORT_ERROR_MARKERS,
    ast_problems,
    build_generation_prompt,
    json_obj_lenient,
    normalize_invariants,
    normalize_test_imports,
    parse_generation,
    target_files,
)
from .support.generation_chat import (
    CONTINUATION_INSTRUCTION,
    DEFAULT_REASONING_BUDGET,
    DEFAULT_REASONING_BUDGET_MESSAGE,
    chat_with_continuation,
    http_chat_continue,
    invariant_reasoning_budget,
    invariant_reasoning_budget_message,
)
from .support import mutation_diagnostics as _mutation_diagnostics
from .support import execution_quality as _execution_quality
_CHAT_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)
_BASE_ERRORS = (OSError, ValueError, subprocess.SubprocessError)
_EDIT_ERRORS = (OSError, ValueError, UnicodeError, KeyError)
_VALIDATE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError,
                    AttributeError, RuntimeError, SyntaxError, UnicodeError,
                    subprocess.SubprocessError)

def _copy_workspace(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=COPY_IGNORE, dirs_exist_ok=True)


def _pytest_env() -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _eval_fanout(value: int | None = None) -> int:
    """Resolve evaluation subprocess concurrency (1 disables fan-out)."""
    if value is None:
        raw = os.environ.get("INVARIANT_EVAL_FANOUT", "").strip()
        if raw:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                value = None
        if value is None:
            value = min(4, max(1, os.cpu_count() or 1))
    try:
        return max(1, min(16, int(value)))
    except (TypeError, ValueError):
        return 1


def _parallel_map(fn, items, fanout: int):
    items = list(items)
    if not items:
        return []
    if fanout <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(fanout, len(items))) as ex:
        return list(ex.map(fn, items))


def run_pytest(scratch: Path, test_file: Path, timeout: float = PYTEST_TIMEOUT_S) -> dict:
    try:
        rel = test_file.relative_to(scratch).as_posix()
    except ValueError:
        rel = str(test_file)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", rel, "-p", "no:cacheprovider"],
            cwd=str(scratch), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=_pytest_env())
        tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-1200:]
        return {"ok": r.returncode == 0, "rc": r.returncode, "tail": tail}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": None, "tail": f"timeout after {timeout}s"}
    except _BASE_ERRORS as exc:  # pragma: no cover - defensive
        return {"ok": False, "rc": None, "tail": f"error: {exc}"[:400]}


def is_import_error(tail: str) -> bool:
    return any(m in (tail or "") for m in IMPORT_ERROR_MARKERS)


def baseline_failure_kind(entry: dict) -> str:
    """Classify why a generated test failed or was excluded on baseline."""
    if entry.get("guards"):
        return "guard"
    if entry.get("flaky"):
        return "flaky"
    baseline = entry.get("baseline") or {}
    if baseline.get("ok"):
        return ""
    tail = str(baseline.get("tail") or "")
    if baseline.get("rc") is None and "timeout" in tail.lower():
        return "timeout"
    lower_tail = tail.lower()
    if "error collecting" in lower_tail \
            or "errors during collection" in lower_tail:
        return "collection"
    if "syntaxerror" in lower_tail or "indentationerror" in lower_tail:
        return "syntax"
    if is_import_error(tail):
        return "import"
    if "AssertionError" in tail or "E   assert" in tail \
            or "\nassert " in tail:
        return "assertion"
    if "Traceback" in tail or "Error" in tail or "Exception" in tail:
        return "exception"
    return "other"


def _baseline_summary(tests: list[dict]) -> dict:
    total = len(tests)
    passed = sum(1 for e in tests if (e.get("baseline") or {}).get("ok"))
    failed = total - passed
    kinds: dict[str, int] = {}
    for entry in tests:
        kind = baseline_failure_kind(entry)
        if kind and kind != "flaky":
            kinds[kind] = kinds.get(kind, 0) + 1
    flaky = sum(1 for e in tests if e.get("flaky"))
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "flaky_excluded": flaky,
        "pass_ratio": round(passed / total, 3) if total else 0.0,
        "failure_kinds": kinds,
    }


COVERAGE_RUNNER = r'''
import json, sys, trace
import pytest
test_rel, out_json = sys.argv[1], sys.argv[2]
tracer = trace.Trace(count=1, trace=0, ignoredirs=[sys.prefix, sys.exec_prefix])
rc = tracer.runfunc(pytest.main, ["-q", test_rel, "-p", "no:cacheprovider"])
data = {}
for (fname, lineno), count in tracer.results().counts.items():
    if count:
        data.setdefault(fname, []).append(lineno)
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump({k: sorted(set(v)) for k, v in data.items()}, fh)
sys.exit(rc)
'''


def run_pytest_with_coverage(scratch: Path, test_file: Path,
                             timeout: float = COVERAGE_TIMEOUT_S) -> dict:
    """Run one test under stdlib trace; return executed lines per file."""
    try:
        rel = test_file.relative_to(scratch).as_posix()
    except ValueError:
        rel = str(test_file)
    token = uuid.uuid4().hex[:12]
    runner = scratch / f"_inv_coverage_runner_{token}.py"
    out_json = scratch / f"_inv_coverage_{token}.json"
    runner.write_text(COVERAGE_RUNNER, encoding="utf-8")
    try:
        if out_json.exists():
            out_json.unlink()
        # Pass basenames relative to cwd=scratch so long workspace roots do not
        # exceed Windows command-line/path limits.
        r = subprocess.run(
            [sys.executable, runner.name, rel, out_json.name],
            cwd=str(scratch), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=_pytest_env())
        data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        return {"ok": r.returncode == 0, "executed": data,
                "tail": ((r.stdout or "") + "\n" + (r.stderr or ""))[-600:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "executed": {}, "tail": f"coverage timeout after {timeout}s"}
    except _BASE_ERRORS as exc:  # pragma: no cover - defensive
        return {"ok": False, "executed": {}, "tail": f"coverage error: {exc}"[:300]}
    finally:
        for p in (runner, out_json):
            try:
                p.unlink()
            except OSError:
                pass


def _executable_lines(path: Path) -> set[int]:
    return _execution_quality.executable_lines(path)


def coverage_of(executed: dict[str, list[int]], ws: Path,
                targets: list[Path]) -> dict:
    return _execution_quality.coverage_of(executed, ws, targets)


# --------------------------------------------------------------------------
# Mutation editing
# --------------------------------------------------------------------------
def apply_edits(root: Path, edits: list) -> dict[Path, str] | None:
    """Apply edits, returning saved originals (path -> text) or None on failure."""
    originals: dict[Path, str] = {}
    try:
        for ed in edits:
            if not isinstance(ed, dict):
                raise ValueError("edit is not an object")
            rel = str(ed.get("path") or "").replace("\\", "/").lstrip("/")
            find = str(ed.get("find") or "")
            repl = str(ed.get("replace") or "")
            if not rel or not find:
                raise ValueError("edit needs path and find")
            p = (root / rel).resolve()
            if root.resolve() not in p.parents and p != root.resolve():
                raise ValueError(f"edit escapes the workspace: {rel}")
            if not p.is_file():
                raise ValueError(f"no such file: {rel}")
            txt = p.read_text(encoding="utf-8", errors="replace")
            if find not in txt:
                raise ValueError(f"find text not present in {rel}")
            if p not in originals:
                originals[p] = txt
            p.write_text(txt.replace(find, repl, 1), encoding="utf-8")
        return originals
    except _EDIT_ERRORS:
        restore_edits(originals)
        return None


def restore_edits(originals: dict[Path, str]) -> None:
    for p, txt in originals.items():
        try:
            p.write_text(txt, encoding="utf-8")
        except (OSError, UnicodeError):
            pass


# --------------------------------------------------------------------------
# Generate (parallel)
# --------------------------------------------------------------------------
def generate_tests(chat_fn, invariants: list[dict], ws: Path, *,
                   fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                   tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                   include_source: bool = True,
                   include_api_card: bool = True,
                   include_exemplar: bool = False,
                   prompt_fn=None,
                   max_n_predict: int | None = None,
                   extend_step: int = 1600, retries: int = 1) -> dict[str, dict]:
    """One model call per invariant, all in flight at once (bounded by fanout).

    A reply cut off by the output cap (finish_reason == "length") is continued
    from its partial output with a larger answer-token cap, up to
    max_n_predict, before it is judged.
    """
    out: dict[str, dict] = {}

    def work(inv: dict) -> tuple[dict, dict]:
        msgs = (prompt_fn(inv, ws, tests_per_invariant) if prompt_fn
                else build_generation_prompt(inv, ws, tests_per_invariant,
                                             include_source, include_api_card,
                                             include_exemplar))
        last: dict = {}
        for attempt in range(retries + 1):
            t0 = time.time()
            final, meta = chat_with_continuation(
                chat_fn, msgs, n_predict, max_n_predict=max_n_predict,
                extend_step=extend_step)
            tm = final.get("timings") or {}
            gen = parse_generation(final.get("content") or "")
            last = {
                "invariant": inv,
                "generation": gen,
                "raw": (final.get("content") or "")[:6000],
                "error": final.get("error"),
                "attempt": attempt,
                "max_tokens": int(meta.get("max_tokens") or n_predict),
                "budget_extensions": list(meta.get("budget_extensions") or []),
                "continuations": list(meta.get("continuations") or []),
                "continuation_turns": int(meta.get("continuation_turns") or 0),
                "reasoning_chars": int(final.get("reasoning_chars") or 0),
                "reasoning_budget_tokens": final.get(
                    "reasoning_budget_tokens"),
                "wall_s": round(time.time() - t0, 3),
                "predicted_n": int(tm.get("predicted_n") or 0),
                "prompt_n": int(tm.get("prompt_n") or 0),
            }
            if gen is not None:
                break
        return inv, last

    with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
        for inv, rec in ex.map(work, invariants):
            out[inv["id"]] = rec
    return out


def generate_once(chat_fn, invariants: list[dict], ws: Path, *, retries: int = 0,
                  **kwargs) -> dict[str, dict]:
    """One-shot test generation with no baseline/oracle feedback.

    Thin wrapper used by test-blind evaluation: generate tests from the prompt
    only and freeze them before any execution against an implementation.
    """
    kwargs.setdefault("retries", retries)
    return generate_tests(chat_fn, invariants, ws, **kwargs)


# --------------------------------------------------------------------------
# Repair (validation-driven retry)
# --------------------------------------------------------------------------
def repair_messages(msgs: list[dict], prev_reply: str, failure_tail: str) -> list[dict]:
    """Back-compat single-failure form of repair_messages_multi."""
    return repair_messages_multi(
        msgs, prev_reply, [{"name": "test", "tail": failure_tail}])


MAX_REPAIR_FAILURES = 4


def failing_tests(chk: dict, tests: list[dict],
                  max_failures: int = MAX_REPAIR_FAILURES) -> list[dict]:
    """Pair baseline results with test names, keeping only the failures."""
    out = []
    for t, ok, tail in zip(tests, chk.get("ok") or [], chk.get("tails") or []):
        if not ok:
            out.append({"name": str(t.get("name") or "test"), "tail": tail or ""})
    return out[:max_failures]


def repair_messages_multi(msgs: list[dict], prev_reply: str,
                          failures: list[dict]) -> list[dict]:
    """Follow-up turn listing EVERY failing test and its pytest tail."""
    block = "\n\n".join(
        f"TEST {f.get('name')} FAILED:\n{f.get('tail') or '(no output)'}"
        for f in failures)
    return list(msgs) + [
        {"role": "assistant", "content": (prev_reply or "")[:4000]},
        {"role": "user", "content": (
            "Several tests failed on the untouched workspace. Fix ALL of them - "
            "each test must pass independently - while keeping them sensitive to "
            "the invariant. Reply with ONLY the same JSON shape (tests + "
            "mutations).\n\nPYTEST OUTPUT:\n" + block[:3000])},
    ]


def _baseline_pass(ws: Path, inv: dict, tests: list[dict], work_root: Path,
                   timeout: float = PYTEST_TIMEOUT_S) -> dict:
    """Cheap baseline-only check: one scratch copy, one pytest run per test."""
    scratch = work_root / f"repair_{inv['id']}"
    out: dict = {"any_ok": False, "ok": [], "tails": []}
    try:
        _copy_workspace(ws, scratch)
        tests_dir = scratch / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        for k, t in enumerate(tests):
            probs = ast_problems(t["code"])
            if probs:
                out["ok"].append(False)
                out["tails"].append("guard rejected: " + "; ".join(probs))
                continue
            tf = tests_dir / f"test_repair_{k}.py"
            tf.write_text(t["code"], encoding="utf-8")
            r = run_pytest(scratch, tf, timeout)
            out["ok"].append(bool(r["ok"]))
            out["tails"].append("" if r["ok"] else r["tail"])
            out["any_ok"] = out["any_ok"] or bool(r["ok"])
        return out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def generate_validated(chat_fn, invariants: list[dict], ws: Path, *,
                       fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                       tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                       include_source: bool = True,
                       include_api_card: bool = True,
                       include_exemplar: bool = False,
                       prompt_fn=None,
                       repair_fn=None,
                       max_n_predict: int | None = None, extend_step: int = 1600,
                       repair_rounds: int = 1, work_root: Path | None = None,
                       pytest_timeout: float = PYTEST_TIMEOUT_S,
                       repair_partial: bool = False) -> dict[str, dict]:
    """Generate, baseline-check, and repair tests in parallel across invariants."""
    generated = generate_tests(chat_fn, invariants, ws, fanout=fanout,
                               n_predict=n_predict,
                               tests_per_invariant=tests_per_invariant,
                               include_source=include_source,
                               include_api_card=include_api_card,
                               include_exemplar=include_exemplar,
                               prompt_fn=prompt_fn,
                               max_n_predict=max_n_predict,
                               extend_step=extend_step)
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_repair_"))
    cap_ceiling = max(int(n_predict), int(max_n_predict or n_predict))
    from .support import invariant_source_mutants as source_mutants
    smoke_mode = (source_mutants.source_mutation_smoke_mode()
                  if include_source else "off")
    smoke_limit = source_mutants.source_mutation_smoke_max_mutants()

    def work(inv: dict) -> tuple[str, dict]:
        rec = generated[inv["id"]]
        rec.setdefault("repairs", [])
        gen = rec.get("generation")
        if not gen:
            return inv["id"], rec
        msgs = (prompt_fn(inv, ws, tests_per_invariant) if prompt_fn
                else build_generation_prompt(inv, ws, tests_per_invariant,
                                             include_source, include_api_card,
                                             include_exemplar))
        for t in gen.get("tests") or []:
            t["code"] = normalize_test_imports(str(t.get("code") or ""), inv, ws)
        best: tuple | None = None  # (score, gen, raw, chk)

        def score_of(chk: dict) -> tuple:
            oks = [bool(x) for x in (chk.get("ok") or [])]
            return (1 if oks and all(oks) else 0,
                    1 if any(oks) else 0, sum(1 for x in oks if x))

        def consider(cur_gen: dict, cur_raw: str, chk: dict) -> tuple:
            nonlocal best
            sc = score_of(chk)
            if best is None or sc > best[0]:
                best = (sc, cur_gen, cur_raw, chk)
            return sc

        for k in range(max(0, int(repair_rounds))):
            chk = _baseline_pass(ws, inv, gen["tests"], root, pytest_timeout)
            consider(gen, rec.get("raw") or "", chk)
            all_ok = bool(chk["ok"]) and all(chk["ok"])
            if all_ok or (chk["any_ok"] and not repair_partial):
                rec["repairs"].append({"round": k, "status": "ok"})
                break
            failures = failing_tests(chk, gen["tests"])
            if not failures:
                rec["repairs"].append({"round": k, "status": "ok"})
                break
            if repair_fn is not None:
                try:
                    rr = repair_fn(msgs, rec.get("raw") or "", failures)
                    gen2 = rr.get("generation")
                    raw2 = (rr.get("raw") or "")[:6000]
                except _CHAT_ERRORS as exc:  # pragma: no cover - defensive
                    rec["repairs"].append({"round": k, "status": "error",
                                           "error": str(exc)[:200]})
                    break
            else:
                new_msgs = repair_messages_multi(msgs, rec.get("raw") or "", failures)
                try:
                    final, _cont_meta = chat_with_continuation(
                        chat_fn, new_msgs, n_predict,
                        max_n_predict=cap_ceiling,
                        extend_step=1600)
                    gen2 = parse_generation(final.get("content") or "")
                    raw2 = (final.get("content") or "")[:6000]
                except _CHAT_ERRORS as exc:  # pragma: no cover - defensive
                    rec["repairs"].append({"round": k, "status": "error",
                                           "error": str(exc)[:200]})
                    break
            rec["repairs"].append({
                "round": k, "status": "repaired" if gen2 else "unparsed",
                "tail": failures[0]["tail"][-400:] if failures else ""})
            if gen2:
                for t in gen2.get("tests") or []:
                    t["code"] = normalize_test_imports(str(t.get("code") or ""), inv, ws)
                chk2 = _baseline_pass(ws, inv, gen2["tests"], root, pytest_timeout)
                consider(gen2, raw2, chk2)
                gen = gen2
            else:
                break
        if best is not None:
            chosen_gen, chosen_raw, chosen_chk = best[1], best[2], best[3]
            # A test that fails on the untouched workspace cannot be evidence
            # for an invariant. When partial repair is enabled, salvage the
            # baseline-passing tests instead of returning a poisoned suite.
            if repair_partial:
                oks = list(chosen_chk.get("ok") or [])
                tests = list(chosen_gen.get("tests") or [])
                kept = [t for t, ok in zip(tests, oks) if ok]
                if len(kept) != len(tests):
                    rec["salvaged_tests"] = len(tests) - len(kept)
                    chosen_gen = dict(chosen_gen, tests=kept)
            rec["generation"] = chosen_gen
            rec["raw"] = chosen_raw
        if smoke_mode != "off" and rec.get("generation") \
                and (rec["generation"].get("tests") or []):
            smoke_tests = list(rec["generation"].get("tests") or [])
            smoke = source_mutants.run_source_mutation_smoke(
                inv, smoke_tests, ws, mode=smoke_mode,
                max_mutants=smoke_limit, work_root=root,
                pytest_timeout=min(float(pytest_timeout), 30.0),
                chat_fn=chat_fn if smoke_mode == "repair" else None,
                n_predict=n_predict)
            repaired_tests = smoke.get("tests")
            rec["source_mutation_smoke"] = {
                k: v for k, v in smoke.items() if k != "tests"}
            added_n = int((smoke.get("repair") or {}).get("added") or 0)
            if smoke_mode == "repair" and isinstance(repaired_tests, list) \
                    and (len(repaired_tests) > len(smoke_tests)
                         or (added_n > 0
                             and repaired_tests != smoke_tests)):
                rec["generation"] = dict(rec["generation"],
                                         tests=list(repaired_tests))
        return inv["id"], rec

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
            for iid, rec in ex.map(work, invariants):
                generated[iid] = rec
    finally:
        if work_root is None:
            shutil.rmtree(root, ignore_errors=True)
    return generated


# --------------------------------------------------------------------------
# Validate (parallel)
# --------------------------------------------------------------------------
def validate_one(rec: dict, ws_src: Path, work_root: Path, *,
                 min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                 min_valid_mutants: int = 1,
                 coverage: bool = False,
                 min_coverage: float = DEFAULT_MIN_COVERAGE,
                 pytest_timeout: float = PYTEST_TIMEOUT_S,
                 coverage_timeout: float = COVERAGE_TIMEOUT_S,
                 mutation_timeout: float | None = None,
                 eval_fanout: int | None = None) -> dict:
    if mutation_timeout is None:
        mutation_timeout = min(pytest_timeout,
                               float(os.environ.get("INVARIANT_MUTATION_TIMEOUT", "45")))
    fanout = _eval_fanout(eval_fanout)
    inv = rec["invariant"]
    gen = rec.get("generation") or {}
    res = {
        "id": inv["id"], "statement": inv["statement"], "target": inv.get("target"),
        "oracle": inv.get("oracle"), "covers": inv.get("covers") or [],
        "verdict": "invalid", "problems": [],
        "tests": [], "mutations": [],
        "mutation_score": None, "valid_mutants": 0, "caught_mutants": 0,
        "has_negative": False, "coverage": None, "wall_s": None,
        "baseline": _baseline_summary([]),
    }
    _execution_quality.attach_mutation_quality(res)
    tests = gen.get("tests") or []
    if not tests:
        res["verdict"] = "no_test"
        res["problems"] = ["no parseable test JSON"]
        return res
    t0 = time.time()
    scratch = work_root / f"inv_{inv['id']}"
    try:
        _copy_workspace(ws_src, scratch)
        tests_dir = scratch / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        good: list[dict] = []
        pending_baseline: list[dict] = []
        for k, t in enumerate(tests):
            entry = {"name": t["name"], "kind": t.get("kind"), "guards": [],
                     "baseline": None, "path": None, "baseline_ok": None,
                     "baseline_failure_kind": None}
            code = normalize_test_imports(str(t.get("code") or ""), inv, ws_src)
            probs = ast_problems(code)
            entry["guards"] = probs
            entry["normalized_imports"] = code != str(t.get("code") or "")
            res["tests"].append(entry)
            if probs:
                continue
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{inv['id']}_{t['name']}_{k}")
            test_file = tests_dir / f"test_inv_{safe}.py"
            test_file.write_text(code, encoding="utf-8")
            pending_baseline.append({
                "entry": entry, "file": test_file, "kind": t.get("kind")})

        def check_baseline(item):
            baseline = run_pytest(scratch, item["file"], pytest_timeout)
            rerun = None
            if baseline["ok"]:
                # a test that passes once but leaks state is not a valid test:
                # rerun it before trusting it for the mutation matrix
                rerun = run_pytest(scratch, item["file"], pytest_timeout)
            return baseline, rerun

        baseline_results = _parallel_map(check_baseline, pending_baseline, fanout)
        for item, (baseline, rerun) in zip(pending_baseline, baseline_results):
            entry = item["entry"]
            entry["baseline"] = baseline
            entry["path"] = item["file"].relative_to(scratch).as_posix()
            if rerun is not None:
                entry["rerun"] = rerun
                if rerun["ok"]:
                    good.append({"entry": entry, "file": item["file"],
                                 "kind": item["kind"]})
                else:
                    entry["flaky"] = True
            if str(item["kind"] or "").lower() == "negative" and baseline["ok"]:
                res["has_negative"] = True
        for entry in res["tests"]:
            entry["baseline_ok"] = bool(
                (entry.get("baseline") or {}).get("ok"))
            entry["baseline_failure_kind"] = baseline_failure_kind(entry)
        res["baseline"] = _baseline_summary(res["tests"])
        if not good:
            res["verdict"] = "invalid"
            res["problems"] = ["no test passes the baseline"]
            return _mutation_diagnostics.maybe_attach_mutation_diagnostics(res, pending_baseline, scratch, lambda f: run_pytest_with_coverage(scratch, f, coverage_timeout), None, gen.get("mutations") or [])

        def run_good_on_mutant(g):
            r = run_pytest(scratch, g["file"], mutation_timeout)
            kind = ("pass" if r["ok"]
                    else "invalid" if is_import_error(r["tail"]) else "fail")
            return g, kind, r

        for mut in gen.get("mutations") or []:
            m = {"description": str(mut.get("description") or "")[:200],
                 "applied": False, "valid": False, "caught": False, "runs": []}
            originals = apply_edits(scratch, mut.get("edits") or [])
            if originals is None:
                m["runs"].append({"test": None, "result": "mutation not applicable"})
                res["mutations"].append(m)
                continue
            m["applied"] = True
            try:
                mutant_results = _parallel_map(
                    run_good_on_mutant, good, fanout)
                for g, kind, raw in mutant_results:
                    m["runs"].append(_execution_quality.mutant_run_record(
                        g["entry"]["name"], kind, raw))
                    if kind in ("pass", "fail"):
                        m["valid"] = True
                    if kind == "fail":
                        m["caught"] = True
            finally:
                restore_edits(originals)
            res["mutations"].append(m)
        _execution_quality.attach_mutation_quality(res)
        valid = [m for m in res["mutations"] if m["valid"]]
        caught = [m for m in valid if m["caught"]]
        res["valid_mutants"] = len(valid)
        res["caught_mutants"] = len(caught)
        score = (len(caught) / len(valid)) if valid else 0.0
        res["mutation_score"] = round(score, 3)
        if not valid:
            res["problems"].append("no valid mutants")
        if coverage:
            targets = _execution_quality.coverage_targets(
                scratch, inv, target_files(inv, scratch),
                rec.get("coverage_targets"))
            if targets:
                union: dict[str, set[int]] = {}
                cov_runs = _parallel_map(
                    lambda g: run_pytest_with_coverage(
                        scratch, g["file"], coverage_timeout),
                    good, fanout)
                for g, cr in zip(good, cov_runs):
                    if not cr.get("ok") and not cr.get("executed"):
                        res["problems"].append(
                            f"coverage run failed for {g['entry']['name']}: "
                            f"{str(cr.get('tail'))[-160:]}")
                        continue
                    for fname, lines in (cr.get("executed") or {}).items():
                        union.setdefault(fname, set()).update(lines)
                cov = coverage_of({k: sorted(v) for k, v in union.items()}, scratch, targets)
                cov["targets"] = [t.relative_to(scratch).as_posix() for t in targets]
                res["coverage"] = cov
        _execution_quality.maybe_attach_suite_checks(res, scratch, good, pytest_timeout)
        weak_reasons = []
        if res["mutation_score"] < min_mutation_score:
            weak_reasons.append(
                f"mutation score {res['mutation_score']:.2f} < {min_mutation_score:.2f}")
        if len(valid) < int(min_valid_mutants):
            weak_reasons.append(
                f"only {len(valid)} valid mutants < {int(min_valid_mutants)}")
        if (coverage and res["coverage"] is not None
                and min_coverage > 0
                and (res["coverage"].get("ratio") or 0.0) < min_coverage):
            weak_reasons.append(
                f"coverage {res['coverage'].get('ratio')} < {min_coverage}")
        if weak_reasons:
            res["verdict"] = "weak"
            res["problems"].extend(weak_reasons)
        else:
            res["verdict"] = "enforced"
        return _mutation_diagnostics.maybe_attach_mutation_diagnostics(res, pending_baseline, scratch, lambda f: run_pytest_with_coverage(scratch, f, coverage_timeout), None, gen.get("mutations") or [])
    except _VALIDATE_ERRORS as exc:
        res["problems"].append(f"validation error: {exc}"[:300])
        return res
    finally:
        res["wall_s"] = round(time.time() - t0, 2)
        shutil.rmtree(scratch, ignore_errors=True)


def validate_generated(generated: dict[str, dict], ws: Path,
                       work_root: Path | None = None,
                       fanout: int = DEFAULT_FANOUT,
                       min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                       min_valid_mutants: int = 1,
                       coverage: bool = False,
                       min_coverage: float = DEFAULT_MIN_COVERAGE,
                       pytest_timeout: float = PYTEST_TIMEOUT_S) -> list[dict]:
    recs = list(generated.values())
    if not recs:
        return []
    keep = work_root is not None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_tests_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
            results = list(ex.map(
                lambda r: validate_one(
                    r, ws, root, min_mutation_score=min_mutation_score,
                    min_valid_mutants=min_valid_mutants,
                    coverage=coverage, min_coverage=min_coverage,
                    pytest_timeout=pytest_timeout), recs))
        for result, rec in zip(results, recs):
            smoke = rec.get("source_mutation_smoke")
            if isinstance(smoke, dict):
                result["source_mutation_smoke"] = smoke
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    return results


# --------------------------------------------------------------------------
# Full report
# --------------------------------------------------------------------------
def summarize(results: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    scores = [r["mutation_score"] for r in results
              if isinstance(r.get("mutation_score"), (int, float))]
    covs = [r["coverage"]["ratio"] for r in results
            if isinstance(r.get("coverage"), dict)
            and isinstance(r["coverage"].get("ratio"), (int, float))]
    neg = sum(1 for r in results if r.get("has_negative"))
    flaky = sum(1 for r in results for t in r.get("tests") or [] if t.get("flaky"))
    baseline = _baseline_summary(
        [t for r in results for t in (r.get("tests") or [])
         if isinstance(t, dict)])
    smoke_rows = [
        r.get("source_mutation_smoke") for r in results
        if isinstance(r.get("source_mutation_smoke"), dict)
        and r["source_mutation_smoke"].get("enabled")]
    summary = {
        "n": len(results), **counts,
        "with_negative_test": neg,
        "flaky_tests_excluded": flaky,
        "mean_mutation_score": round(sum(scores) / len(scores), 3) if scores else None,
        "mean_target_coverage": round(sum(covs) / len(covs), 3) if covs else None,
        "baseline_tests": baseline,
    }
    if smoke_rows:
        smoke_scores = [float(s.get("score") or 0.0)
                        for s in smoke_rows
                        if isinstance(s.get("score"), (int, float))]
        summary["source_mutation_smoke"] = {
            "runs": len(smoke_rows),
            "mean_score": round(sum(smoke_scores) / len(smoke_scores), 3)
            if smoke_scores else None,
            "survivors": sum(len(s.get("survivors") or [])
                             for s in smoke_rows),
        }
    return summary


def build_report(chat_fn, invariants: object, ws: Path, *,
                 fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                 tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                 min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                 min_valid_mutants: int = 1,
                 coverage: bool = False,
                 min_coverage: float = DEFAULT_MIN_COVERAGE) -> dict:
    invs = normalize_invariants(invariants)
    t0 = time.time()
    generated = generate_tests(chat_fn, invs, ws, fanout=fanout,
                               n_predict=n_predict,
                               tests_per_invariant=tests_per_invariant)
    from .support import invariant_source_mutants as source_mutants
    smoke_mode = source_mutants.source_mutation_smoke_mode()
    if smoke_mode != "off":
        smoke_limit = source_mutants.source_mutation_smoke_max_mutants()
        for inv in invs:
            rec = generated.get(inv["id"])
            if not rec or not (rec.get("generation") or {}).get("tests"):
                continue
            smoke_tests = list(rec["generation"]["tests"])
            smoke = source_mutants.run_source_mutation_smoke(
                inv, smoke_tests, ws, mode=smoke_mode,
                max_mutants=smoke_limit,
                chat_fn=chat_fn if smoke_mode == "repair" else None,
                n_predict=n_predict)
            repaired = smoke.get("tests")
            rec["source_mutation_smoke"] = {
                k: v for k, v in smoke.items() if k != "tests"}
            added_n = int((smoke.get("repair") or {}).get("added") or 0)
            if smoke_mode == "repair" and isinstance(repaired, list) \
                    and (len(repaired) > len(smoke_tests)
                         or (added_n > 0 and repaired != smoke_tests)):
                rec["generation"] = dict(rec["generation"],
                                         tests=list(repaired))
    gen_s = round(time.time() - t0, 2)
    t1 = time.time()
    results = validate_generated(generated, ws, fanout=fanout,
                                 min_mutation_score=min_mutation_score,
                                 min_valid_mutants=min_valid_mutants,
                                 coverage=coverage, min_coverage=min_coverage)
    val_s = round(time.time() - t1, 2)
    total_prompt = sum(int(r.get("prompt_n") or 0) for r in generated.values())
    total_pred = sum(int(r.get("predicted_n") or 0) for r in generated.values())
    return {
        "workspace": str(ws),
        "fanout": fanout,
        "tests_per_invariant": tests_per_invariant,
        "min_mutation_score": min_mutation_score,
        "min_valid_mutants": min_valid_mutants,
        "coverage_enabled": coverage,
        "generation_wall_s": gen_s,
        "validation_wall_s": val_s,
        "aggregate_prompt_tokens": total_prompt,
        "aggregate_predicted_tokens": total_pred,
        "aggregate_pred_tok_s": round(total_pred / gen_s, 2) if gen_s > 0 else None,
        "summary": summarize(results),
        "invariants": results,
        "raw_generations": {k: {"raw": v.get("raw"), "wall_s": v.get("wall_s"),
                               "predicted_n": v.get("predicted_n")}
                            for k, v in generated.items()},
    }


# --------------------------------------------------------------------------
# HTTP chat (only used by the CLI; keeps this module importable without the harness)
# --------------------------------------------------------------------------
def http_chat(port: int, messages: list[dict], n_predict: int,
              timeout: float = 600.0, *, temperature: float | None = None,
              top_k: int | None = None, seed: int | None = None,
              thinking: bool | None = None, grammar: str | None = None,
              model: str | None = None,
              reasoning_budget_tokens: int | None = None,
              reasoning_budget_message: str | None = None) -> dict:
    if thinking is None:
        thinking = os.environ.get("INVARIANT_THINKING", "0") != "0"
    answer_tokens = max(1, int(n_predict))
    body = {
        "model": str(model or os.environ.get("HARNESS_CHAT_MODEL", "local-model")),
        "messages": messages,
        "max_tokens": answer_tokens,
        "temperature": float(temperature if temperature is not None
                             else os.environ.get("INVARIANT_TEMP", "0.3")),
        "top_k": int(top_k if top_k is not None else 20),
        "seed": int(seed if seed is not None else os.environ.get("INVARIANT_SEED", "0")),
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if thinking:
        if reasoning_budget_tokens is None:
            budget = invariant_reasoning_budget()
        else:
            try:
                budget = max(0, int(reasoning_budget_tokens))
            except (TypeError, ValueError):
                budget = invariant_reasoning_budget()
        total = answer_tokens + budget
        body["max_tokens"] = int(total)
        body["reasoning_budget_tokens"] = min(budget, max(0, total - 1))
        msg = (reasoning_budget_message
               if reasoning_budget_message is not None
               else invariant_reasoning_budget_message())
        if str(msg or "").strip():
            body["reasoning_budget_message"] = str(msg).strip()
    if grammar:
        body["grammar"] = grammar
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    choice = (d.get("choices") or [{}])[0] if isinstance(d, dict) else {}
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    return {"content": content,
            "reasoning": reasoning,
            "timings": d.get("timings") or {},
            "finish_reason": choice.get("finish_reason"),
            "message_id": str(d.get("message_id") or d.get("id") or "") if isinstance(d, dict) else "",
            "reasoning_budget_tokens": body.get("reasoning_budget_tokens"),
            "request_max_tokens": int(body["max_tokens"]),
            "wall_s": round(time.time() - t0, 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--invariants-file", required=True,
                    help="JSON list of invariant strings/objects, or a design JSON with an 'invariants' list")
    ap.add_argument("--out", default="")
    ap.add_argument("--port", type=int, default=0,
                    help="llama-server port; omit with --dry-run")
    ap.add_argument("--fanout", type=int, default=DEFAULT_FANOUT)
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    ap.add_argument("--tests-per-invariant", type=int, default=DEFAULT_TESTS_PER_INVARIANT)
    ap.add_argument("--min-mutation-score", type=float, default=DEFAULT_MIN_MUTATION_SCORE)
    ap.add_argument("--min-valid-mutants", type=int, default=3,
                    help="minimum number of applicable mutants before an invariant "
                         "can be judged enforced")
    ap.add_argument("--coverage", type=int, default=0,
                    help="measure target line coverage with stdlib trace")
    ap.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    ap.add_argument("--source-mutation-smoke",
                    choices=("off", "smoke", "repair"), default=None,
                    help="optional source-derived self-mutation smoke mode "
                         "for non-blind generation (default: env/off)")
    ap.add_argument("--dry-run", action="store_true",
                    help="normalize and print prompts without calling a model")
    args = ap.parse_args(argv)
    if args.source_mutation_smoke is not None:
        os.environ["INVARIANT_SOURCE_MUTATION_SMOKE"] = \
            args.source_mutation_smoke

    ws = Path(args.workspace).resolve()
    if not ws.exists():
        raise SystemExit(f"workspace missing: {ws}")
    invs = json.loads(Path(args.invariants_file).read_text(encoding="utf-8"))
    if isinstance(invs, dict):
        invs = invs.get("invariants") or []
    norm = normalize_invariants(invs)
    if args.dry_run:
        print(json.dumps({"n": len(norm), "invariants": norm}, indent=1))
        for inv in norm:
            msgs = build_generation_prompt(inv, ws, args.tests_per_invariant)
            print(f"\n==== {inv['id']} prompt chars: {sum(len(m['content']) for m in msgs)}")
            print(msgs[1]["content"][:600])
        return 0
    if not args.port:
        raise SystemExit("--port is required unless --dry-run")
    report = build_report(
        lambda msgs, n: http_chat(args.port, msgs, n), invs, ws,
        fanout=args.fanout, n_predict=args.n_predict,
        tests_per_invariant=args.tests_per_invariant,
        min_mutation_score=args.min_mutation_score,
        min_valid_mutants=args.min_valid_mutants,
        coverage=bool(args.coverage), min_coverage=args.min_coverage)
    text = json.dumps(report, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("WROTE", args.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
