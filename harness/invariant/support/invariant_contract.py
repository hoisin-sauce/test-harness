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

MAX_STATEMENT_OBLIGATIONS = 20

_HINT_SPECS: list[tuple[str, str, str]] = [
    ("type_validation",
     "type-validation matrix: test invalid types/values with the exact "
     "documented exception class where the invariant states validation",
     r"\b(?:int|float|str|bool|bytes|dict|list|set|tuple|none|type)\b"),
    ("falsy_defaults",
     "falsy vs None/defaults: distinguish None from other falsy values; "
     "test omitted default and explicit same default where stated",
     r"\b(?:none|default|defaults|omit|omitted|missing)\b"),
    ("order_discriminator",
     "order discriminator: choose input whose insertion order differs from "
     "the required output order and assert the exact sequence",
     r"\b(?:order|ordered|sort|sorted|ascending|descending|lexicographic)\b"),
    ("normalization",
     "normalization matrix: where the invariant states a normalization, "
     "case, whitespace or formatting rule, vary equivalent inputs and "
     "assert both equivalence and distinctness where stated",
     r"\b(?:normaliz|case|whitespace|casefold|trim)\w*"),
    ("copy_alias",
     "copy/alias isolation: mutate returned collections and original "
     "inputs after calls and re-check stored state/output",
     r"\b(?:copy|copies|mutat|alias|rebuild|independent|fresh)\w*"),
    ("idempotence",
     "idempotence/repetition: repeat the documented operation and assert "
     "the stated second-call result and unchanged state",
     r"\b(?:idempot|repeat|repeated|twice|again|stable|stability)\w*"),
    ("boundary",
     "boundary/off-by-one matrix: test below, exact boundary, above and "
     "far-range values for every numeric/limit clause",
     r"(?:>=|<=|>|<|==|!=|\b(?:boundary|limit|bounds?|range|exact|"
     r"at least|at most|equal)\b)"),
    ("validation_failure",
     "validation/failure contract: every documented rejection raises the "
     "exact named exception class and leaves state unchanged",
     r"\b(?:raise|raises|error|reject|rejects|invalid|must be|otherwise|"
     r"exception)\b"),
    ("state_sequence",
     "multi-step state sequence: run documented multi-step sequences "
     "against an independent expected model and assert each return value "
     "and observable state after every step",
     r"\b(?:state|sequence|transition|count|counts|counter|reset|step)\b"),
    ("precedence",
     "precedence/combination matrix: conflicting inputs exercise "
     "duplicates, priority/tie-breaking and combined fields as stated",
     r"\b(?:merge|merged|duplicate|duplicates|priority|precedence|"
     r"winner|highest|conflict)\b"),
    ("return_contract",
     "return contract: assert exact documented return value and type "
     "where stated",
     r"\b(?:return|returns|yields|produces)\b"),
    ("collection_semantics",
     "collection comparison contract: assert the stated collection "
     "equality, membership or ordering semantics instead of assuming a "
     "different representation",
     r"\b(?:set|dict|list|tuple|collection|sequence|ordered|unordered|"
     r"member|membership|union)\b"),
    ("deterministic_order",
     "deterministic-order contract: if the invariant states only that "
     "output order is deterministic, assert repeated-call stability; "
     "assert exact ordering only when a specific order is stated",
     r"\b(?:deterministic|deterministically|determinism)\b"),
]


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
    inv_id = str(inv.get("id") or "I1").strip() or "I1"
    obs: list[dict] = []
    for idx, clause in enumerate(split_clauses(stmt), 1):
        obs.append({"id": f"{inv_id}:clause:{idx}", "kind": "clause",
                    "required": True, "line": 0, "text": clause})

    try:
        from . import branch_isolation as _bi
        expectations = _bi.extract_branch_expectations(
            None, inv, max_items=_bi.STATEMENT_BRANCH_MAX)
    except (ValueError, TypeError, KeyError, AttributeError, ImportError):
        expectations = []
    alias_map = _bi.statement_branch_alias_map(expectations, inv_id) \
        if expectations else {}
    for bidx, exp in enumerate(expectations, 1):
        key = _bi._semantic_key(exp.condition_text, exp.outcome_text)
        alias = alias_map.get(key, f"{inv_id}:branch:{bidx}")
        obs.append({
            "id": alias, "kind": "branch",
            "required": True, "line": 0,
            "text": "branch isolation: " + _bi.isolation_text(exp) + (
                f" [source: {exp.source_ref}]" if exp.source_ref else ""),
        })

    for key, text, pattern in _HINT_SPECS:
        try:
            matched = re.search(pattern, low) is not None
        except re.error:
            matched = False
        if matched and text not in [o["text"] for o in obs]:
            obs.append({"id": f"{inv_id}:hint:{key}", "kind": "hint",
                        "required": False, "line": 0, "text": text})
    if (re.search(r"[a-z_][a-z0-9_]*\s*=\s*[^=]", low)
            or re.search(r"\b[a-z_]+\s+None\b", low)):
        msg = ("default-value matrix: for every parameter with a stated default, "
               "test omitted argument and explicit equal default, plus a "
               "different explicit value where behavior differs")
        if msg not in {o["text"] for o in obs}:
            obs.append({"id": f"{inv_id}:hint:default_values", "kind": "hint",
                        "required": False, "line": 0, "text": msg})
    # Keep statement clauses first, then edge-class hints; dedupe and cap.
    seen: set[str] = set()
    out: list[dict] = []
    for o in obs:
        if o["text"] in seen:
            continue
        seen.add(o["text"])
        out.append(o)
    return out[:max(1, int(max_items))]


def render_prioritized_obligation_lines(
        header_lines: list[str], entries: list[tuple[str, str, bool]], *,
        max_chars: int, manifest_label: str) -> list[str]:
    """Fit obligation lines while always keeping required IDs visible."""
    lines = list(header_lines)
    try:
        budget = max(0, int(max_chars))
    except (TypeError, ValueError):
        budget = 0
    used = sum(len(line) + 1 for line in lines)
    omitted_optional = False
    for required_pass in (True, False):
        for _oid, line, required in entries:
            if bool(required) != required_pass or not line:
                continue
            if used + len(line) + 1 <= budget:
                lines.append(line)
                used += len(line) + 1
            elif not required:
                omitted_optional = True
    required_ids: list[str] = []
    for oid, _line, required in entries:
        if required and oid and oid not in required_ids:
            required_ids.append(oid)
    if omitted_optional:
        lines.append(
            "- ... (optional hint prose omitted to keep required IDs visible)")
    if required_ids:
        lines.append(
            f"{manifest_label} (exact validator-checked IDs; cite in "
            "covers/intent): " + ", ".join(required_ids))
    return lines


def statement_obligation_card(obligations: list[dict], *,
                              blind: bool = False,
                              max_chars: int = 2600) -> str:
    if not obligations:
        return ""
    guardrail = (
        "do NOT add tests for unstated helpers, private fields, or "
        "validation/branches not stated in the invariant"
        if blind else
        "do NOT add tests for synthetic-only helpers, private fields, or "
        "validation/branches not stated in the invariant"
    )
    lines = [
        "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS (derived ONLY from the "
        "invariant statement; cover every REQUIRED clause with concrete "
        "contract-grounded assertions; OPTIONAL hints are guidance only and "
        "must not become standalone tests; " + guardrail + "):",
    ]
    if any(str(ob.get("kind") or "") == "branch" for ob in obligations
           if isinstance(ob, dict)):
        try:
            from . import branch_isolation as _bi
            lines.append("BRANCH ISOLATION GUIDANCE: "
                         + _bi.BRANCH_ISOLATION_GUIDANCE)
        except ImportError:
            pass
    entries: list[tuple[str, str, bool]] = []
    for i, ob in enumerate(obligations, 1):
        oid = str(ob.get("id") or "").strip()
        kind = str(ob.get("kind") or "").strip().lower()
        required = ob.get("required")
        if required is None:
            required = kind == "clause"
        label = "[REQUIRED clause]" if required else "[OPTIONAL hint]"
        if kind and kind not in ("clause", "hint"):
            label += f" [{kind}]"
        if oid:
            label += f" ({oid})"
        text = str(ob.get("text") or "")
        line = f"{i}. {label} {text}" if text else f"{i}. {label}"
        entries.append((oid, line, bool(required)))
    lines = render_prioritized_obligation_lines(
        lines, entries, max_chars=max_chars,
        manifest_label="REQUIRED INVARIANT OBLIGATION IDS")
    return "\n".join(lines) + "\n"


def build_statement_obligation_prompt(inv: dict, ws: Path,
                                      tests_per_invariant: int = 2, *,
                                      include_source: bool = True,
                                      include_api_card: bool = True,
                                      synthetic_source: bool = True,
                                      include_exemplar: bool = False) -> list[dict]:
    from .. import prompts as prompt_mod
    msgs = prompt_mod.build_generation_prompt(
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
