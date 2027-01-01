"""Plan-first invariant test generation (experimental A/B candidate).

Two-stage generation:
  1. enumerate the invariant's equivalence classes (one short line each);
  2. write the tests with the class list in the prompt, one test per class.

Not wired into the default pipeline; the frozen default path is untouched.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import invariant_tests as it

CLASSES_SYS = (
    "You analyze ONE invariant before any test is written. Enumerate the "
    "equivalence classes the invariant quantifies over: matching and "
    "non-matching inputs, boundaries, empty/None cases, wrong types, ordering, "
    "idempotence, and the negative (violation) behavior. Reply with ONLY JSON: "
    '{"classes": ["short class description", ...]}'
)

N_PREDICT_CLASSES = 600


def build_classes_prompt(inv: dict, ws: Path) -> list[dict]:
    base = it.build_generation_prompt(inv, ws, 1)
    user = (base[1]["content"]
            + "\n\nFirst enumerate the equivalence classes as JSON now "
              '(do not write tests yet): {"classes": ["..."]}')
    return [{"role": "system", "content": CLASSES_SYS}, {"role": "user", "content": user}]


def parse_classes(text: object) -> list[str] | None:
    obj = it.json_obj_lenient(text)
    if not isinstance(obj, dict):
        return None
    classes = obj.get("classes")
    if not isinstance(classes, list):
        return None
    out = [str(x).strip() for x in classes if str(x or "").strip()]
    return out or None


def build_planned_test_prompt(inv: dict, ws: Path, classes: list[str],
                              tests_per_invariant: int = it.DEFAULT_TESTS_PER_INVARIANT
                              ) -> list[dict]:
    msgs = it.build_generation_prompt(inv, ws, tests_per_invariant)
    msgs = [dict(m) for m in msgs]
    block = ("EQUIVALENCE CLASSES (write at least one test per class):\n"
             + "\n".join(f"- {c}" for c in classes) + "\n")
    marker = "Reply with the tests"
    content = msgs[1]["content"]
    if marker in content:
        msgs[1]["content"] = content.replace(marker, block + "\n" + marker, 1)
    else:
        msgs[1]["content"] = content + "\n" + block
    return msgs


def generate_plan_first(chat_fn, invariants: list[dict], ws: Path, *,
                        fanout: int = it.DEFAULT_FANOUT,
                        n_predict: int = it.N_PREDICT,
                        tests_per_invariant: int = it.DEFAULT_TESTS_PER_INVARIANT,
                        max_n_predict: int | None = None) -> dict[str, dict]:
    """Classes then tests per invariant, all invariants in flight at once."""
    cap_ceiling = max(int(n_predict), int(max_n_predict or n_predict))

    def work(inv: dict) -> tuple[str, dict]:
        cres = chat_fn(build_classes_prompt(inv, ws), N_PREDICT_CLASSES)
        classes = parse_classes(cres.get("content") or "")
        rec: dict = {"invariant": inv, "classes": classes,
                     "classes_raw": (cres.get("content") or "")[:2000],
                     "generation": None}
        if not classes:
            rec["error"] = "no equivalence classes parsed"
            return inv["id"], rec
        msgs = build_planned_test_prompt(inv, ws, classes, tests_per_invariant)
        res, meta = it.chat_with_continuation(
            chat_fn, msgs, n_predict, max_n_predict=cap_ceiling,
            extend_step=1600)
        rec["generation"] = it.parse_generation(res.get("content") or "")
        rec["raw"] = (res.get("content") or "")[:6000]
        rec["max_tokens"] = int(meta.get("max_tokens") or n_predict)
        rec["continuation_turns"] = int(meta.get("continuation_turns") or 0)
        return inv["id"], rec

    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
        for iid, rec in ex.map(work, invariants):
            out[iid] = rec
    return out
