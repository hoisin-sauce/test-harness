"""Oracle-free, statement-derived contract obligations for blind mode.

In source-blind generation the only authoritative input is the invariant
statement plus target/covers.  Extracting obligations from the model's own
synthetic implementation would turn synthetic-only branches, invented
validation or helper APIs into mandatory tests, so blind prompts use this
deterministic statement-only obligation card instead.

No gold source, tests, mutants or fixture IDs enter these helpers.
"""
from __future__ import annotations

import re
from pathlib import Path

import invariant_tests as it

MAX_STATEMENT_OBLIGATIONS = 20


def split_clauses(statement: str, cap: int = 8) -> list[str]:
    text = re.sub(r"\s+", " ", str(statement or "")).strip()
    if not text:
        return []
    parts = re.split(r";\s*|\.\s+(?=[A-Z])", text)
    out: list[str] = []
    for p in parts:
        p = p.strip(" .")
        if len(p) >= 6 and p not in out:
            out.append(p[:300])
    return out[:cap]


def statement_obligations(inv: dict,
                          max_items: int = MAX_STATEMENT_OBLIGATIONS) -> list[dict]:
    """Deterministic test obligations derived only from the invariant text."""
    stmt = str(inv.get("statement") or "")
    low = stmt.lower()
    obs: list[dict] = []
    for clause in split_clauses(stmt):
        obs.append({"kind": "clause", "line": 0, "text": clause})

    hints: list[tuple[str, tuple[str, ...]]] = [
        ("type-validation matrix: test invalid types/values with the exact "
         "documented exception class where the invariant states validation",
         ("bool", "int ", "int)", "must be an int", "type", "float")),
        ("falsy vs None/defaults: distinguish None from other falsy values; "
         "test omitted default and explicit same default where stated",
         ("none", "default", "omit", "missing")),
        ("order discriminator: choose input whose insertion order differs from "
         "the required output order and assert the exact sequence",
         ("order", "sort", "lexicographic", "ascending", "descending")),
        ("case/whitespace matching matrix: matching, non-matching, case "
         "variation and leading/trailing whitespace variation where stated",
         ("case", "lower", "upper", "strip", "whitespace", "prefix",
          "startswith", "suffix", "endswith")),
        ("copy/alias isolation: mutate returned collections and original "
         "inputs after calls and re-check stored state/output",
         ("copy", "mutat", "alias", "rebuild", "new dict", "new list",
          "does not change its input")),
        ("idempotence/repetition: repeat the documented operation and assert "
         "the stated second-call result and unchanged state",
         ("idempot", "repeat", "twice", "again")),
        ("boundary/off-by-one matrix: test below, exact boundary, above and "
         "far-range values for every numeric/limit clause",
         ("boundary", "limit", "length", "max", "min", "range", "exact",
          "at least", "at most", ">=", "<=", "> ", "< ", "equals", "equal")),
        ("validation/failure contract: every documented rejection raises the "
         "exact named exception class and leaves state unchanged",
         ("raise", "error", "reject", "invalid", "must be", "otherwise")),
        ("multi-step state sequence: run documented multi-step sequences "
         "against an independent expected model and assert each return value "
         "and observable state after every step",
         ("state", "sequence", "count", "reset")),
        ("precedence/merge matrix: conflicting inputs exercise duplicates, "
         "priority/winner, tie-breaking, and merged fields as stated",
         ("merge", "duplicate", "priority", "winner", "highest", "precedence")),
        ("return contract: assert exact documented return value and type "
         "where stated",
         ("return", "returns", "true", "false")),
        ("merged-collection contract: when the invariant says sets/collections "
         "are merged, assert set equality/union membership rather than an "
         "unspecified list order; when text/strings are merged, assert "
         "component membership rather than separator/order unless stated",
         ("merged", "merge", "sets", "set ")),
        ("deterministic-order contract: if the invariant states only that "
         "output order is deterministic, assert repeated-call stability; "
         "assert exact ordering only when a specific order is stated",
         ("deterministic", "deterministically")),
    ]
    for text, keys in hints:
        if any(k in low for k in keys) and text not in [o["text"] for o in obs]:
            obs.append({"kind": "hint", "line": 0, "text": text})
    if (re.search(r"[a-z_][a-z0-9_]*\s*=\s*[^=]", low)
            or re.search(r"\b[a-z_]+\s+None\b", low)):
        msg = ("default-value matrix: for every parameter with a stated default, "
               "test omitted argument and explicit equal default, plus a "
               "different explicit value where behavior differs")
        if msg not in {o["text"] for o in obs}:
            obs.append({"kind": "hint", "line": 0, "text": msg})
    # Keep statement clauses first, then edge-class hints; dedupe and cap.
    seen: set[str] = set()
    out: list[dict] = []
    for o in obs:
        if o["text"] in seen:
            continue
        seen.add(o["text"])
        out.append(o)
    return out[:max(1, int(max_items))]


def statement_obligation_card(obligations: list[dict]) -> str:
    if not obligations:
        return ""
    lines = [
        "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS (derived ONLY from the "
        "invariant statement; cover every applicable clause with concrete "
        "assertions; do NOT add tests for synthetic-only helpers, private "
        "fields, or validation/branches not stated in the invariant):",
    ]
    for i, ob in enumerate(obligations, 1):
        lines.append(f"{i}. [{ob['kind']}] {ob['text']}")
    return "\n".join(lines) + "\n"


def build_statement_obligation_prompt(inv: dict, ws: Path,
                                      tests_per_invariant: int = 2, *,
                                      include_source: bool = True,
                                      include_api_card: bool = True,
                                      synthetic_source: bool = True,
                                      include_exemplar: bool = False) -> list[dict]:
    msgs = it.build_generation_prompt(
        inv, ws, tests_per_invariant, include_source=include_source,
        include_api_card=include_api_card, include_exemplar=include_exemplar,
        synthetic_source=synthetic_source)
    card = statement_obligation_card(statement_obligations(inv))
    if not card:
        return msgs
    user = msgs[1]["content"]
    marker = "Reply with the tests and counterexample mutations as JSON now."
    if marker in user:
        user = user.replace(marker, card + "\n" + marker)
    else:
        user += "\n\n" + card
    return [msgs[0], {"role": "user", "content": user}]
