"""Mutation-guided repair (experimental A/B candidate).

If a candidate test suite passes baseline but survives some of its own
mutations (verdict `weak`), feed the surviving mutation descriptions back and
ask for tests that fail under exactly those mutations.

Not wired into the default pipeline; staged for the next simulation after the
current runs are graded.
"""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it

REPAIR_SYS = (
    "You strengthen a pytest test suite so that previously surviving code "
    "mutations are caught. Keep every existing test unchanged and add ONLY "
    "new tests that fail when the listed mutations are applied. Reply with "
    "ONLY JSON: "
    '{"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}]}'
)

MAX_SURVIVORS_SHOWN = 6


def surviving_mutations(vr: dict) -> list[str]:
    """Descriptions of applicable mutations the candidate tests did not catch."""
    out = []
    for m in vr.get("mutations") or []:
        if isinstance(m, dict) and m.get("valid") and not m.get("caught"):
            desc = str(m.get("description") or "").strip()
            if desc:
                out.append(desc)
    return out[:MAX_SURVIVORS_SHOWN]


def build_repair_prompt(inv: dict, tests: list[dict], survivors: list[str]) -> list[dict]:
    names = ", ".join(str(t.get("name") or "test") for t in tests if isinstance(t, dict))
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n"
            f"TARGET: {inv.get('target') or ''}\n\n"
            f"EXISTING TESTS (keep unchanged): {names}\n\n"
            "MUTATIONS THAT SURVIVED (your tests still passed when these code "
            "edits were applied - add tests that FAIL under each of them):\n"
            + "\n".join(f"- {s}" for s in survivors)
            + "\n\nReply with the additional tests as JSON now.")
    return [{"role": "system", "content": REPAIR_SYS},
            {"role": "user", "content": user}]


def mutation_guided_repair(chat_fn, inv: dict, gen: dict, ws: Path | None,
                           work_root: Path | None = None, *,
                           rounds: int = 1, n_predict: int = 2000,
                           fanout: int = 1) -> dict:
    """Validate, then ask for tests targeting surviving mutants (bounded)."""
    import shutil
    import tempfile

    gen = dict(gen)
    history: list[dict] = []
    own_root = work_root is None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_mutrep_"))
    try:
        for k in range(max(0, int(rounds)) + 1):
            vr = it.validate_one({"invariant": inv, "generation": {
                "tests": gen.get("tests") or [],
                "mutations": gen.get("mutations") or []}},
                ws, root, min_valid_mutants=1)
            survivors = surviving_mutations(vr)
            history.append({"round": k, "score": vr.get("mutation_score"),
                            "verdict": vr.get("verdict"),
                            "survivors": len(survivors)})
            if not survivors or k == rounds:
                break
            msgs = build_repair_prompt(inv, gen.get("tests") or [], survivors)
            res = chat_fn(msgs, int(n_predict))
            new = it.parse_generation(res.get("content") or "")
            history[-1]["repair"] = "unparsed" if not new else f"added {len(new['tests'])}"
            if not new:
                break
            gen["tests"] = list(gen.get("tests") or []) + list(new["tests"])
        return {"generation": gen, "history": history,
                "final_score": history[-1]["score"] if history else None}
    finally:
        if own_root:
            shutil.rmtree(root, ignore_errors=True)
