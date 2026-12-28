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

    hints: list[tuple[str, str]] = [
        ("type-validation matrix: test invalid types/values with the exact "
         "documented exception class where the invariant states validation",
         r"\b(?:int|float|str|bool|bytes|dict|list|set|tuple|none|type)\b"),
        ("falsy vs None/defaults: distinguish None from other falsy values; "
         "test omitted default and explicit same default where stated",
         r"\b(?:none|default|defaults|omit|omitted|missing)\b"),
        ("order discriminator: choose input whose insertion order differs from "
         "the required output order and assert the exact sequence",
         r"\b(?:order|ordered|sort|sorted|ascending|descending|lexicographic)\b"),
        ("normalization matrix: where the invariant states a normalization, "
         "case, whitespace or formatting rule, vary equivalent inputs and "
         "assert both equivalence and distinctness where stated",
         r"\b(?:normaliz|case|whitespace|casefold|trim)\w*"),
        ("copy/alias isolation: mutate returned collections and original "
         "inputs after calls and re-check stored state/output",
         r"\b(?:copy|copies|mutat|alias|rebuild|independent|fresh)\w*"),
        ("idempotence/repetition: repeat the documented operation and assert "
         "the stated second-call result and unchanged state",
         r"\b(?:idempot|repeat|repeated|twice|again|stable|stability)\w*"),
        ("boundary/off-by-one matrix: test below, exact boundary, above and "
         "far-range values for every numeric/limit clause",
         r"(?:>=|<=|>|<|==|!=|\b(?:boundary|limit|bounds?|range|exact|"
         r"at least|at most|equal)\b)"),
        ("validation/failure contract: every documented rejection raises the "
         "exact named exception class and leaves state unchanged",
         r"\b(?:raise|raises|error|reject|rejects|invalid|must be|otherwise|"
         r"exception)\b"),
        ("multi-step state sequence: run documented multi-step sequences "
         "against an independent expected model and assert each return value "
         "and observable state after every step",
         r"\b(?:state|sequence|transition|count|counts|counter|reset|step)\b"),
        ("precedence/combination matrix: conflicting inputs exercise "
         "duplicates, priority/tie-breaking and combined fields as stated",
         r"\b(?:merge|merged|duplicate|duplicates|priority|precedence|"
         r"winner|highest|conflict)\b"),
        ("return contract: assert exact documented return value and type "
         "where stated",
         r"\b(?:return|returns|yields|produces)\b"),
        ("collection comparison contract: assert the stated collection "
         "equality, membership or ordering semantics instead of assuming a "
         "different representation",
         r"\b(?:set|dict|list|tuple|collection|sequence|ordered|unordered|"
         r"member|membership|union)\b"),
        ("deterministic-order contract: if the invariant states only that "
         "output order is deterministic, assert repeated-call stability; "
         "assert exact ordering only when a specific order is stated",
         r"\b(?:deterministic|deterministically|determinism)\b"),
    ]
    for text, pattern in hints:
        try:
            matched = re.search(pattern, low) is not None
        except re.error:
            matched = False
        if matched and text not in [o["text"] for o in obs]:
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
