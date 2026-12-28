"""Adversarial-guided test repair (experimental methodology candidate).

Given a generated test suite and a known subtly wrong implementation (an
adversarial candidate that passes the suite but violates the invariant), ask
the model to add ONLY tests that pass on the reference implementation and fail
on the candidate.  Every proposed test is checked on CPU against both
workspaces; only tests that pass the reference and fail the candidate for a
non-import assertion/behavior failure are appended.

Why this is different from M28 (self-mutant repair): the repair target is an
actual implementation produced by an adversarial agent, not a mutant the same
model already knows how to catch.
"""
from __future__ import annotations

import re
import shutil
import tempfile
import uuid
from pathlib import Path

import invariant_tests as it

ADV_REPAIR_SYS = (
    "You strengthen a pytest test suite against a known subtly incorrect "
    "implementation. You receive the invariant, the reference source, the "
    "existing tests, the candidate source and the claimed violation. Add ONLY "
    "new tests (do not modify or repeat existing tests) that PASS on the "
    "reference implementation and FAIL on the candidate implementation by "
    "checking the violated invariant clause. Each test must be a standalone "
    "pytest function with concrete assertions and no network. Reply with ONLY "
    'JSON: {"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}]}'
)


def build_adversarial_repair_prompt(inv: dict, tests: list[dict],
                                    candidate_source: str, violation: str,
                                    ws: Path, *,
                                    include_source: bool = True) -> list[dict]:
    covers = ", ".join(inv.get("covers") or []) or "(none)"
    existing = "\n".join(
        f"- {t.get('name')} ({t.get('kind', 'positive')})"
        for t in tests or [] if isinstance(t, dict))
    parts = [
        f"INVARIANT {inv['id']}: {inv['statement']}\n"
        f"TARGET: {inv.get('target') or ''}\n"
        f"COVERS: {covers}\n\n"
        f"EXISTING TESTS (keep unchanged, do not duplicate):\n{existing or '(none)'}\n"
    ]
    if include_source:
        targets = it.target_files(inv, ws)
        src = "\n\n".join(
            f"FILE {p.relative_to(ws).as_posix()}:\n"
            f"{p.read_text(encoding='utf-8', errors='replace')}"
            for p in targets)
        if src:
            parts.append("REFERENCE IMPLEMENTATION (new tests must PASS on this):\n" + src)
    parts.append(
        "CANDIDATE INCORRECT IMPLEMENTATION (new tests must FAIL on this):\n"
        + (candidate_source or ""))
    if violation:
        parts.append("CLAIMED VIOLATION: " + str(violation)[:600])
    parts.append("Reply with the additional tests as JSON now.")
    return [{"role": "system", "content": ADV_REPAIR_SYS},
            {"role": "user", "content": "\n\n".join(parts)}]


def evaluate_new_tests(inv: dict, new_tests: list[dict], ws_src: Path,
                       candidate_source: str, work_root: Path | None = None,
                       *, pytest_timeout: float = it.PYTEST_TIMEOUT_S) -> dict:
    """Keep only tests that pass reference and fail candidate (non-import)."""
    res: dict = {"accepted": [], "rejected": [], "problems": []}
    targets = it.target_files(inv, ws_src)
    if not targets:
        res["problems"].append("no target module file")
        return res
    rel = targets[0].relative_to(ws_src).as_posix()
    if not (candidate_source or "").strip():
        res["problems"].append("empty candidate source")
        return res
    keep = work_root is not None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_advrep_"))
    root.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    base = root / f"advrep_base_{tag}"
    cand = root / f"advrep_cand_{tag}"
    try:
        it._copy_workspace(ws_src, base)
        it._copy_workspace(ws_src, cand)
        (cand / rel).parent.mkdir(parents=True, exist_ok=True)
        (cand / rel).write_text(candidate_source, encoding="utf-8")
        for pyc in cand.glob("**/__pycache__"):
            shutil.rmtree(pyc, ignore_errors=True)
        (base / "adv_new_tests").mkdir(parents=True, exist_ok=True)
        (cand / "adv_new_tests").mkdir(parents=True, exist_ok=True)
        accepted: list[dict] = []
        for k, t in enumerate(new_tests or []):
            if not isinstance(t, dict):
                continue
            code = str(t.get("code") or "")
            name = str(t.get("name") or f"test_new_{k}")
            entry = {"name": name, "kind": t.get("kind") or "positive"}
            if it.ast_problems(code):
                res["rejected"].append({"name": name, "reason": "guard"})
                continue
            fn = re.sub(r"[^A-Za-z0-9_]+", "_", f"new_{name}_{k}") + ".py"
            bfile = base / "adv_new_tests" / fn
            cfile = cand / "adv_new_tests" / fn
            bfile.write_text(code, encoding="utf-8")
            cfile.write_text(code, encoding="utf-8")
            rb = it.run_pytest(base, bfile, pytest_timeout)
            if not rb.get("ok"):
                res["rejected"].append(
                    {"name": name, "reason": "fails_reference",
                     "tail": str(rb.get("tail"))[-200:]})
                continue
            rc = it.run_pytest(cand, cfile, pytest_timeout)
            if rc.get("ok"):
                res["rejected"].append({"name": name, "reason": "passes_candidate"})
                continue
            if it.is_import_error(str(rc.get("tail") or "")):
                res["rejected"].append(
                    {"name": name, "reason": "import_error_on_candidate"})
                continue
            accepted.append({"name": name, "kind": entry["kind"], "code": code})
        res["accepted"] = accepted
        return res
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
        res["problems"].append(f"evaluation error: {exc}"[:300])
        return res
    finally:
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(cand, ignore_errors=True)
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def adversarial_guided_repair(chat_fn, inv: dict, gen: dict,
                              candidate_source: str, violation: str, ws: Path,
                              work_root: Path | None = None, *,
                              rounds: int = 1, n_predict: int = 2400,
                              include_source: bool = True) -> dict:
    """Ask for tests that catch the adversarial candidate, validate, append."""
    gen = dict(gen)
    gen["tests"] = list(gen.get("tests") or [])
    initial_n = len(gen["tests"])
    history: list[dict] = []
    for k in range(max(0, int(rounds))):
        msgs = build_adversarial_repair_prompt(
            inv, gen["tests"], candidate_source, violation, ws,
            include_source=include_source)
        try:
            reply = chat_fn(msgs, int(n_predict))
            content = (reply or {}).get("content") or ""
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
            history.append({"round": k, "status": "error", "error": str(exc)[:200]})
            break
        parsed = it.parse_generation(content)
        if not parsed:
            history.append({"round": k, "status": "unparsed"})
            break
        norm_tests = []
        for nt in parsed["tests"]:
            code = it.normalize_test_imports(str(nt.get("code") or ""), inv, ws)
            if it.ast_problems(code):
                continue
            norm_tests.append(dict(nt, code=code))
        ev = evaluate_new_tests(inv, norm_tests, ws, candidate_source,
                                work_root)
        added = ev["accepted"]
        if added:
            gen["tests"].extend(added)
        history.append({"round": k, "status": "ok",
                        "proposed": len(parsed["tests"]),
                        "accepted": len(added),
                        "rejected": ev["rejected"][:6],
                        "problems": ev["problems"]})
        if added:
            break
    return {"generation": gen, "history": history,
            "n_added": len(gen["tests"]) - initial_n}
