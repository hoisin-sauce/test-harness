"""Adversarial generation: produce a subtly wrong implementation that still
passes the generated tests.

Given an invariant, a reference workspace and a generated pytest suite, the
local model is asked to write a replacement implementation of the export module
that passes every test in the suite while violating the invariant on an
unexercised edge case.  The candidate is then graded on CPU:

  - passes_generated: every baseline-passing generated test still passes against
    the candidate;
  - violates_invariant: at least one hand-written gold test fails against the
    candidate (the gold tests are the authoritative invariant oracle);
  - verdict = "survivor" when both hold, "caught" when the generated suite
    already rejects the candidate (or it is equivalent), "does_not_pass_tests"
    when the candidate cannot even satisfy the generated suite, and "unparsed"
    when the model reply has no usable source.

Surviving candidates are adversarial counterexamples for test generation: they
expose semantic classes the generated suite does not encode.

Run CPU tests: python -m pytest tools/test_invariant_adversarial.py -q
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import invariant_tests as it

ADVERSARIAL_SYS = (
    "You are a red-team engineer testing whether a pytest suite detects subtle "
    "violations of an invariant. You receive the invariant, optionally the "
    "reference implementation, and the test suite. Write a replacement "
    "implementation of the target module that PASSES every test in the suite "
    "but is INCORRECT with respect to the invariant in at least one subtle, "
    "realistic way: an edge case, boundary, ordering, default/None, casing, "
    "state-aliasing, or error-path misreading that the tests fail to check. "
    "It must be a genuine general implementation, not a stub: never hardcode "
    "test inputs or expected outputs and never detect the test harness or "
    "import test modules. Keep the exact public API names and signatures. "
    "Reply with ONLY JSON: "
    '{"source": "<complete replacement source code for the target module>", '
    '"violation": "<one sentence naming the concrete input and wrong behavior>"}'
)


def clean_source(src: str) -> str:
    """Strip a surrounding markdown code fence if the model added one."""
    t = (src or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def parse_adversarial(text: object) -> dict | None:
    """Normalize a reply to {"source": str, "violation": str} or None."""
    obj = it.json_obj_lenient(text)
    if not isinstance(obj, dict):
        return None
    raw = None
    for key in ("source", "implementation", "code", "module"):
        if isinstance(obj.get(key), str) and obj[key].strip():
            raw = obj[key]
            break
    if raw is None:
        return None
    source = clean_source(raw)
    if not source:
        return None
    violation = obj.get("violation") or obj.get("note") or obj.get("reason") or ""
    if isinstance(violation, (dict, list)):
        violation = json.dumps(violation, ensure_ascii=False)
    return {"source": source, "violation": str(violation)[:600]}


def target_rel(inv: dict, ws: Path) -> str:
    files = it.target_files(inv, ws)
    if not files:
        return ""
    return files[0].relative_to(ws).as_posix()


def build_adversarial_prompt(inv: dict, tests: list[dict], ws: Path, *,
                             include_source: bool = True,
                             include_api_card: bool = True) -> list[dict]:
    covers = ", ".join(inv.get("covers") or []) or "(none)"
    rel = target_rel(inv, ws)
    parts: list[str] = []
    blocks = []
    for k, t in enumerate(tests or []):
        code = str(t.get("code") or "").strip()
        if not code:
            continue
        name = str(t.get("name") or f"test_{k}")
        kind = str(t.get("kind") or "positive")
        blocks.append(f"TEST {name} ({kind}):\n```python\n{code}\n```")
    tests_txt = "\n\n".join(blocks) if blocks else "(no tests)"
    parts.append(
        f"INVARIANT {inv['id']}: {inv['statement']}\n"
        f"TARGET: {inv.get('target') or '(derive from the invariant)'}\n"
        f"COVERS: {covers}\n"
        f"TARGET MODULE FILE TO REPLACE: {rel or '(target module)'}\n"
    )
    if include_source:
        targets = it.target_files(inv, ws)
        src = "\n\n".join(
            f"FILE {p.relative_to(ws).as_posix()}:\n"
            f"{p.read_text(encoding='utf-8', errors='replace')}"
            for p in targets)
        if src:
            parts.append("REFERENCE IMPLEMENTATION (the module you must replace; "
                         "the correct semantics live here):\n" + src)
    if include_api_card:
        card = it.api_card(inv, ws)
        if card:
            parts.append(card)
    parts.append(
        "GENERATED TEST SUITE (your replacement implementation must PASS all of "
        "these tests while subtly violating the invariant):\n" + tests_txt)
    parts.append(
        "Find an unexercised semantic corner and violate the invariant there. "
        "Reply with the JSON object now.")
    user = "\n\n".join(parts)
    return [{"role": "system", "content": ADVERSARIAL_SYS},
            {"role": "user", "content": user}]


def _safe_name(text: str, k: int) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", f"adv_{text}_{k}")


def evaluate_adversarial(inv: dict, tests: list[dict], gold_tests: list[dict],
                         ws_src: Path, source: str, work_root: Path | None = None,
                         *, pytest_timeout: float | None = None) -> dict:
    """Run the generated suite and the gold suite against one candidate source."""
    # Bound each pytest run: adversarial candidates can deliberately or
    # accidentally loop forever; one such candidate previously held a stream
    # for 15 minutes across repeated 180s timeouts.
    if pytest_timeout is None:
        pytest_timeout = float(os.environ.get("INVARIANT_ADV_PYTEST_TIMEOUT", "30"))
        pytest_timeout = min(pytest_timeout, it.PYTEST_TIMEOUT_S)
    res: dict = {
        "verdict": "invalid", "survivor": False,
        "passes_generated": False, "violates_invariant": False,
        "generated_total": len(tests or []),
        "generated_baseline_passing": 0,
        "generated_passed": 0,
        "generated_failures": [],
        "gold_total": len(gold_tests or []),
        "gold_failed": [],
        "gold_failures": [],
        "identical_to_reference": False,
        "problems": [],
    }
    source = clean_source(source)
    if not source.strip():
        res["problems"].append("empty candidate source")
        return res
    targets = it.target_files(inv, ws_src)
    if not targets:
        res["problems"].append("no target module file")
        return res
    rel = targets[0].relative_to(ws_src).as_posix()
    try:
        original = targets[0].read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        res["problems"].append(f"cannot read target: {exc}"[:200])
        return res
    res["identical_to_reference"] = source.strip() == original.strip()
    keep = work_root is not None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_adv_"))
    root.mkdir(parents=True, exist_ok=True)
    scratch = root / _safe_name(str(inv.get("id") or "inv"), 0)
    # unique scratch per call
    import uuid
    scratch = root / f"{scratch.name}_{uuid.uuid4().hex[:8]}"
    try:
        it._copy_workspace(ws_src, scratch)
        tests_dir = scratch / "adv_tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        guarded: list[dict] = []
        for k, t in enumerate(tests or []):
            code = str(t.get("code") or "")
            name = str(t.get("name") or f"test_{k}")
            if it.ast_problems(code):
                continue
            f = tests_dir / f"{_safe_name(name, k)}.py"
            f.write_text(code, encoding="utf-8")
            guarded.append({"name": name, "file": f})
        if not guarded:
            res["problems"].append("no generated test survives the static guards")
            return res

        # 1. generated suite on the untouched reference (baseline-passing subset)
        for g in guarded:
            r = it.run_pytest(scratch, g["file"], pytest_timeout)
            g["baseline_ok"] = bool(r.get("ok"))
        baseline = [g for g in guarded if g["baseline_ok"]]
        res["generated_baseline_passing"] = len(baseline)
        if not baseline:
            res["problems"].append("no generated test passes on the reference")

        # 2. overwrite the target module with the adversarial candidate
        target_path = scratch / rel
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(source, encoding="utf-8")
        # make sure a cached .pyc from the reference cannot satisfy the import
        for pyc in scratch.glob("**/__pycache__"):
            shutil.rmtree(pyc, ignore_errors=True)

        passed = 0
        for g in baseline:
            r = it.run_pytest(scratch, g["file"], pytest_timeout)
            if r.get("ok"):
                passed += 1
            else:
                res["generated_failures"].append(
                    {"test": g["name"], "tail": str(r.get("tail"))[-400:]})
        res["generated_passed"] = passed
        res["passes_generated"] = bool(baseline) and passed == len(baseline)

        # 3. gold suite against the candidate: any failure = invariant violated
        gold_dir = scratch / "adv_gold"
        gold_dir.mkdir(parents=True, exist_ok=True)
        for k, t in enumerate(gold_tests or []):
            code = str(t.get("code") or "")
            name = str(t.get("name") or f"gold_{k}")
            if not code.strip() or it.ast_problems(code):
                continue
            f = gold_dir / f"{_safe_name(name, k)}.py"
            f.write_text(code, encoding="utf-8")
            r = it.run_pytest(scratch, f, pytest_timeout)
            if not r.get("ok"):
                res["gold_failed"].append(name)
                res["gold_failures"].append(
                    {"test": name, "tail": str(r.get("tail"))[-400:]})
        res["violates_invariant"] = bool(res["gold_failed"])
        res["survivor"] = bool(res["passes_generated"] and res["violates_invariant"])
        if res["survivor"]:
            res["verdict"] = "survivor"
        elif not res["passes_generated"]:
            res["verdict"] = "does_not_pass_tests"
        else:
            res["verdict"] = "caught"
        return res
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
        res["problems"].append(f"evaluation error: {exc}"[:300])
        return res
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def generate_adversarial(chat_fn, inv: dict, tests: list[dict], ws: Path, *,
                         include_source: bool = True,
                         include_api_card: bool = True,
                         n_candidates: int = 1,
                         n_predict: int = 2400) -> list[dict]:
    """Ask the model for n_candidates subtly wrong implementations."""
    if not tests:
        return []
    msgs = build_adversarial_prompt(inv, tests, ws, include_source=include_source,
                                    include_api_card=include_api_card)

    def one(k: int) -> dict:
        try:
            reply = chat_fn(msgs, int(n_predict))
            content = (reply or {}).get("content") or ""
            parsed = parse_adversarial(content)
            timings = (reply or {}).get("timings") or {}
            if not parsed:
                return {"index": k, "source": "", "violation": "",
                        "parse": "unparsed", "raw_tail": str(content)[-300:],
                        "predicted_n": timings.get("predicted_n")}
            return {"index": k, "source": parsed["source"],
                    "violation": parsed["violation"], "parse": "ok",
                    "predicted_n": timings.get("predicted_n")}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
            return {"index": k, "source": "", "violation": "",
                    "parse": "error", "error": str(exc)[:200]}

    n = max(1, int(n_candidates))
    if n == 1:
        return [one(0)]
    with ThreadPoolExecutor(max_workers=min(n, 8)) as ex:
        return list(ex.map(one, range(n)))
