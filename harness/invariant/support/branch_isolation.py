"""Generic public branch-isolation expectations.

Expectations are derived ONLY from explicit condition/outcome clauses in the
public contract/invariant text.  Clauses that cannot be decomposed into one
unambiguous condition and one stated outcome are ignored (fail closed); this
module never uses domain keyword categories, phrase blocklists, source code,
hidden tests, or fixture data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from . import constraint_model as cm
from . import invariant_contract as ic

VALID_VARIATION_AXES = ("position", "state", "membership", "boundary",
                        "other")
STATEMENT_BRANCH_MAX = 12
_NAME_STOPWORDS = frozenset({
    "and", "are", "but", "for", "from", "has", "have", "into", "its",
    "not", "only", "returns", "raises", "leaves", "that", "the", "their",
    "then", "this", "true", "false", "value", "values", "with", "when",
    "whenever", "while", "yields", "produces", "result", "input", "given",
})

BRANCH_ISOLATION_GUIDANCE = (
    "for each explicit branch, exercise the stated condition as the sole "
    "deciding condition with every other stated precondition satisfied or "
    "non-triggering; assert the documented outcome and any documented state "
    "or unchanged state; vary stated positions/states and parameterize "
    "repetitive rows."
)

_CONDITIONAL_MARKERS = {
    "if", "when", "whenever", "unless", "while", "else", "otherwise",
}
_SUPPORTED_MARKERS = {"if", "when", "whenever", "while"}
_OUTCOME_SUBJECT_RE = re.compile(
    r"^(?:[a-z_][a-z0-9_.]*\s*\([^()]*\)\s*|"
    r"[a-z_][a-z0-9_.]*\s+(?=(?:returns?|raises?|yields?|produces?)\b))")
_DELIM_CHARS = {",", ";", ":"}
_STATE_RE = re.compile(r"\b(?:state|states|unchanged)\b", re.I)
_STATE_AXIS_RE = re.compile(
    r"\b(?:state|states|stateful|transition|transitions|unchanged)\b", re.I)
_POSITION_RE = re.compile(
    r"\b(?:first|last|middle|position|positions|positional|index|indices|"
    r"adjacent|order|ordered|ordering|sequence|head|tail|sorted|sort)\b",
    re.I)
_MEMBERSHIP_RE = re.compile(
    r"\b(?:member|members|membership|present|absent|missing|contains|"
    r"containing|subset|collection|distinct|duplicate|duplicates|unique|"
    r"identity|identical)\b", re.I)
_BOUNDARY_RE = re.compile(
    r"\b(?:boundary|boundaries|threshold|thresholds|limit|limits|"
    r"at\s+least|at\s+most|between|below|above|exactly)\b|"
    r"(?:>=|<=|==|!=|<|>)", re.I)
_OTHER_RE = re.compile(
    r"\b(?:each|every|any)\s+(?:element|elements|item|items|entry|entries|"
    r"member|members|value|values|input|inputs|state|states|position|"
    r"positions)\b", re.I)


@dataclass(frozen=True)
class BranchExpectation:
    """Neutral branch-isolation expectation derived from a public clause."""

    id: str
    parent_id: str
    condition_text: str
    outcome_text: str
    background_preconditions: tuple[str, ...] = ()
    state_observation: str = ""
    variation_axis: str | None = None
    source_ref: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "condition_text": self.condition_text,
            "outcome_text": self.outcome_text,
            "background_preconditions": list(self.background_preconditions),
            "state_observation": self.state_observation,
            "variation_axis": self.variation_axis,
            "source_ref": self.source_ref,
        }

    def __getitem__(self, key: str):
        return self.as_dict()[key]

    def get(self, key: str, default=None):
        return self.as_dict().get(key, default)


def _text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _norm(value: object) -> str:
    return _text(value).casefold()


def _semantic_key(condition: object, outcome: object) -> tuple[str, str]:
    """Canonical branch identity ignoring a leading callable subject."""
    text = _OUTCOME_SUBJECT_RE.sub("", _norm(outcome)).strip()
    return _norm(condition), text


def _slug(value: object) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _norm(value)).strip("_")
    return slug[:32] or "branch"


def _markers(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    depth = 0
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (ch.isalpha() or ch == "_"):
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
            j = i
            while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j].lower()
            if prev_ok and word in _CONDITIONAL_MARKERS:
                out.append((word, i, j))
            i = j
            continue
        i += 1
    return out


def _top_level_delimiters(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    depth = 0
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            if ch in _DELIM_CHARS:
                out.append((ch, i, i + 1))
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                prev_ok = (i == 0
                           or not (text[i - 1].isalnum() or text[i - 1] == "_"))
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                if prev_ok and text[i:j].lower() == "then":
                    out.append(("then", i, j))
                i = j
                continue
        i += 1
    return out


def _clean_fragment(value: str) -> str:
    return value.strip().strip(" \t\r\n,;:.").strip()


def parse_condition_outcome(clause: object) -> tuple[str, str] | None:
    """Return (condition, outcome) for one explicit conditional clause only."""
    text = _text(clause)
    if len(text) < 8:
        return None
    markers = _markers(text)
    if len(markers) != 1:
        return None
    word, start, end = markers[0]
    if word not in _SUPPORTED_MARKERS:
        return None
    if start == 0:
        delims = _top_level_delimiters(text[end:])
        if not delims:
            return None
        _kind, dstart, dend = delims[0]
        delim_text = text[end:][dstart:dend].strip().lower()
        if delim_text not in (",", ";", ":", "then"):
            return None
        condition = _clean_fragment(text[end:end + dstart])
        outcome = _clean_fragment(text[end + dend:])
        if len(condition) < 3 or len(outcome) < 3:
            return None
        return condition, outcome
    before = text[:start]
    if before.rstrip().endswith(":"):
        return None
    if any(True for _ in _top_level_delimiters(before)):
        return None
    outcome = _clean_fragment(before)
    condition = _clean_fragment(text[end:])
    if len(condition) < 3 or len(outcome) < 3:
        return None
    cond_delims = _top_level_delimiters(condition)
    if any(kind in _DELIM_CHARS for kind, _s, _e in cond_delims):
        return None
    return condition, outcome


def _state_observation(outcome: str) -> str:
    if _STATE_RE.search(outcome or ""):
        return _clean_fragment(outcome)
    return ""


def _variation_axis(clause: str, condition: str, outcome: str) -> str | None:
    joined = f"{condition} {outcome}"
    if (cm.numeric_bounds(clause)
            or cm.length_constraints(clause)
            or _BOUNDARY_RE.search(clause)):
        return "boundary"
    if _POSITION_RE.search(joined):
        return "position"
    if _MEMBERSHIP_RE.search(joined):
        return "membership"
    if _STATE_AXIS_RE.search(joined):
        return "state"
    if _OTHER_RE.search(joined):
        return "other"
    return None


def _parse_sources(
        contract: object, invariant: dict | None,
        extra_texts: list[tuple[str, str, str]] | None = None,
        max_items: int = 12) -> list[BranchExpectation]:
    raw: list[dict] = []
    inv = invariant if isinstance(invariant, dict) else {}
    inv_id = _text(inv.get("id")) or "I1"
    statement = _text(inv.get("statement"))
    if statement:
        for idx, clause in enumerate(ic.split_clauses(statement), 1):
            raw.append({
                "clause": clause,
                "source_ref": f"{inv_id}:clause:{idx}",
                "parent_id": f"{inv_id}:clause:{idx}",
                "group": f"inv:{inv_id}",
            })
    if isinstance(contract, dict):
        exports = [e for e in (contract.get("exports") or [])
                   if isinstance(e, dict)]
        for entry in exports[:24]:
            symbol = _text(entry.get("symbol")) or "(export)"
            behavior = entry.get("behavior")
            if isinstance(behavior, str):
                behavior = [behavior]
            if isinstance(behavior, (list, tuple)):
                for bidx, item in enumerate(behavior[:16]):
                    if not isinstance(item, str) or not item.strip():
                        continue
                    for cidx, clause in enumerate(
                            ic.split_clauses(item, cap=12), 1):
                        raw.append({
                            "clause": clause,
                            "source_ref": (f"contract:{symbol}:behavior:"
                                           f"{bidx}:{cidx}"),
                            "parent_id": (f"contract:{symbol}:behavior:"
                                          f"{bidx}:{cidx}"),
                            "group": f"contract:{symbol}",
                        })
            for field_name in ("returns", "raises"):
                value = entry.get(field_name)
                values = value if isinstance(value, (list, tuple)) else [value]
                for vidx, item in enumerate(values[:12]):
                    if not isinstance(item, str) or not item.strip():
                        continue
                    for cidx, clause in enumerate(
                            ic.split_clauses(item, cap=8), 1):
                        raw.append({
                            "clause": clause,
                            "source_ref": (f"contract:{symbol}:{field_name}:"
                                           f"{vidx}:{cidx}"),
                            "parent_id": (f"contract:{symbol}:{field_name}:"
                                          f"{vidx}:{cidx}"),
                            "group": f"contract:{symbol}",
                        })
            params = entry.get("parameters")
            pairs: list[tuple[str, str]] = []
            if isinstance(params, dict):
                pairs = [(str(k), _text(v)) for k, v in params.items()]
            elif isinstance(params, (list, tuple)):
                for item in params:
                    if isinstance(item, dict) and item.get("name"):
                        pairs.append((str(item["name"]),
                                      _text(item.get("description")
                                            or item.get("desc") or "")))
            for pname, pdesc in pairs[:16]:
                if not pdesc:
                    continue
                for cidx, clause in enumerate(
                        ic.split_clauses(pdesc, cap=8), 1):
                    raw.append({
                        "clause": clause,
                        "source_ref": (f"contract:{symbol}:parameter:"
                                       f"{pname}:{cidx}"),
                        "parent_id": (f"contract:{symbol}:parameter:"
                                      f"{pname}:{cidx}"),
                        "group": f"contract:{symbol}",
                    })
    for text, prefix, group in extra_texts or []:
        for idx, clause in enumerate(ic.split_clauses(text, cap=16), 1):
            raw.append({
                "clause": clause,
                "source_ref": f"{prefix}:{idx}",
                "parent_id": f"{prefix}:{idx}",
                "group": group,
            })

    parsed: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    group_conditions: dict[str, list[str]] = {}
    for item in raw:
        pair = parse_condition_outcome(item["clause"])
        if pair is None:
            continue
        condition, outcome = pair
        key = _semantic_key(condition, outcome)
        if key in seen:
            continue
        seen.add(key)
        entry = dict(item)
        entry["condition"] = condition
        entry["outcome"] = outcome
        parsed.append(entry)
        bucket = group_conditions.setdefault(item["group"], [])
        if _norm(condition) not in {_norm(x) for x in bucket}:
            bucket.append(condition)

    out: list[BranchExpectation] = []
    for idx, item in enumerate(parsed[:max(1, int(max_items))], 1):
        condition = item["condition"]
        outcome = item["outcome"]
        clause = item["clause"]
        background = tuple(
            cond for cond in group_conditions.get(item["group"], [])
            if _norm(cond) != _norm(condition))[:4]
        digest = hashlib.sha1(
            f"{item['source_ref']}:{_norm(condition)}:{_norm(outcome)}".encode(
                "utf-8")).hexdigest()[:6]
        exp_id = (f"branch:{item['parent_id']}:"
                  f"{_slug(condition + ' ' + outcome)}_{digest}")
        out.append(BranchExpectation(
            id=exp_id,
            parent_id=item["parent_id"],
            condition_text=condition,
            outcome_text=outcome,
            background_preconditions=background,
            state_observation=_state_observation(outcome),
            variation_axis=_variation_axis(clause, condition, outcome),
            source_ref=item["source_ref"],
        ))
    return out


def extract_branch_expectations(
        contract: object = None,
        invariant: dict | None = None,
        *,
        max_items: int = 12) -> list[BranchExpectation]:
    """Extract explicit branch expectations from public contract/invariant."""
    return _parse_sources(contract, invariant, max_items=max_items)


def extract_branch_expectations_from_text(
        text: object, *, prefix: str = "text", max_items: int = 12
        ) -> list[BranchExpectation]:
    """Extract explicit branch expectations from one public text block."""
    return _parse_sources({}, None,
                          extra_texts=[(_text(text), prefix, f"text:{prefix}")],
                          max_items=max_items)


def isolation_text(expectation: BranchExpectation | dict) -> str:
    exp = (expectation.as_dict() if isinstance(expectation, BranchExpectation)
           else dict(expectation))
    condition = _text(exp.get("condition_text"))
    outcome = _text(exp.get("outcome_text"))
    text = (
        f"when {condition} -> {outcome}; test this branch as the sole "
        "deciding condition with every other stated precondition satisfied "
        "and non-triggering; assert the documented outcome"
    )
    if _text(exp.get("state_observation")):
        text += " and the documented state/unchanged-state observation"
    axis = _text(exp.get("variation_axis"))
    if axis:
        text += (f"; cover representative {axis} variations and "
                 "parameterize repetitive rows")
    return text


def _expectation_dict(raw: object) -> dict:
    if isinstance(raw, BranchExpectation):
        return raw.as_dict()
    return dict(raw) if isinstance(raw, dict) else {}


def branch_case_id(inv_id: str, condition: str, outcome: str,
                   source_ref: str = "") -> str:
    """Deterministic validator obligation ID for one explicit branch."""
    digest = hashlib.sha1(
        f"{_text(source_ref)}:{_norm(condition)}:"
        f"{_norm(outcome)}".encode("utf-8")).hexdigest()[:6]
    slug = _slug(f"{condition} {outcome}")
    return f"case:{_text(inv_id) or 'I1'}:branch:{slug}_{digest}"


def statement_branch_alias_map(
        expectations: list[BranchExpectation | dict], inv_id: str = "I1",
        *, max_items: int = STATEMENT_BRANCH_MAX) -> dict[tuple[str, str], str]:
    """Map semantic branch keys to deterministic statement branch IDs."""
    inv_id = _text(inv_id) or "I1"
    prefix = f"{inv_id}:clause:"
    out: dict[tuple[str, str], str] = {}
    for raw in expectations or []:
        exp = _expectation_dict(raw)
        if not _text(exp.get("source_ref")).startswith(prefix):
            continue
        condition = _text(exp.get("condition_text"))
        outcome = _text(exp.get("outcome_text"))
        if not condition or not outcome:
            continue
        key = _semantic_key(condition, outcome)
        if key in out:
            continue
        if len(out) >= max(1, int(max_items)):
            break
        out[key] = f"{inv_id}:branch:{len(out) + 1}"
    return out


def branch_obligations(expectations: list[BranchExpectation | dict], *,
                       inv_id: str = "I1", symbol: str = "",
                       max_items: int = 12) -> list[dict]:
    """Convert branch expectations into ordinary public obligation records."""
    out: list[dict] = []
    inv_id = _text(inv_id) or "I1"
    alias_map = statement_branch_alias_map(expectations, inv_id)
    for raw in expectations or []:
        if len(out) >= max(1, int(max_items)):
            break
        exp = _expectation_dict(raw)
        condition = _text(exp.get("condition_text"))
        outcome = _text(exp.get("outcome_text"))
        if not condition or not outcome:
            continue
        source_ref = _text(exp.get("source_ref"))
        oid = branch_case_id(inv_id, condition, outcome, source_ref)
        alias = alias_map.get(_semantic_key(condition, outcome))
        ob = {
            "id": oid,
            "kind": "branch",
            "symbol": symbol,
            "parameter": "",
            "requirement": f"branch isolation: {isolation_text(exp)}",
            "families": [],
            "evidence": source_ref[:260] or
            _text(f"{condition} -> {outcome}")[:260],
            "severity": "blocking",
            "aliases": [alias] if alias else [],
            "branch_isolation": {
                "condition_text": condition,
                "outcome_text": outcome,
                "background_preconditions": [
                    _text(x) for x in (exp.get("background_preconditions")
                                       or []) if _text(x)],
                "state_observation": _text(exp.get("state_observation")),
                "variation_axis": exp.get("variation_axis"),
                "source_ref": source_ref,
            },
        }
        out.append(ob)
    return out


def render_branch_isolation(
        expectations: list[BranchExpectation | dict], *,
        max_chars: int = 1800) -> str:
    """Render concise generic branch-isolation rows for cards/matrices."""
    items = [x.as_dict() if isinstance(x, BranchExpectation) else dict(x)
             for x in (expectations or [])]
    if not items:
        return ""
    lines = [
        "BRANCH ISOLATION EXPECTATIONS (derived only from explicit public "
        "condition/outcome clauses; " + BRANCH_ISOLATION_GUIDANCE + "):"
    ]
    entries: list[tuple[str, str, bool]] = []
    alias_maps: dict[str, dict[tuple[str, str], str]] = {}
    for item in items:
        condition = _text(item.get("condition_text"))
        outcome = _text(item.get("outcome_text"))
        if not condition or not outcome:
            continue
        oid = _text(item.get("id"))
        source_ref = _text(item.get("source_ref"))
        line = f"- [{oid}] {isolation_text(item)}"
        inv_id = source_ref.split(":", 1)[0] if ":clause:" in source_ref else ""
        if inv_id and inv_id not in alias_maps:
            alias_maps[inv_id] = statement_branch_alias_map(
                [i for i in items if _text(i.get("source_ref"))
                 .startswith(f"{inv_id}:clause:")], inv_id)
        if not inv_id:
            case_id = branch_case_id("I1", condition, outcome, source_ref)
            line += f" [validator case id: {case_id}]"
        else:
            alias = alias_maps[inv_id].get(_semantic_key(condition, outcome))
            case_id = branch_case_id(inv_id, condition, outcome, source_ref)
            line += f" [validator case id: {case_id}"
            if alias:
                line += f"; statement alias: {alias}"
            line += "]"
        entries.append((oid, line, True))
    lines = ic.render_prioritized_obligation_lines(
        lines, entries, max_chars=max_chars,
        manifest_label="REQUIRED BRANCH OBLIGATION IDS")
    return "\n".join(lines) + "\n"


def _test_covers(test: dict) -> set[str]:
    out: set[str] = set()
    raw = test.get("covers")
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, (list, tuple)):
        for item in raw:
            value = _text(item)
            if value:
                out.add(value)
                if value.startswith("case:"):
                    out.add(value[len("case:"):])
    intent = _text(test.get("intent"))
    if intent:
        out.add(intent)
    return out


def _name_tokens(value: object) -> set[str]:
    return {tok for tok in re.findall(r"[a-z][a-z0-9]*", _norm(value))
            if len(tok) >= 3 and tok not in _NAME_STOPWORDS}


def _candidate_tests_for_branch(info: dict, test_dicts: list[dict],
                                group_aliases: set[str]) -> list[str]:
    """Name tests whose metadata/name safely matches an existing branch."""
    condition = _text(info.get("condition_text"))
    outcome = _text(info.get("outcome_text"))
    source_ref = _text(info.get("source_ref"))
    parent_id = _text(info.get("parent_id"))
    cond_tokens = _name_tokens(condition)
    if len(cond_tokens) < 2:
        return []
    candidates: list[str] = []
    for test in test_dicts:
        covers = _test_covers(test)
        if covers & group_aliases:
            continue
        name = _text(test.get("name"))
        if not name:
            continue
        metadata_hit = bool(
            (source_ref and source_ref in covers)
            or (parent_id and parent_id in covers))
        name_tokens = _name_tokens(name) | _name_tokens(
            " ".join(str(x) for x in covers))
        semantic_hit = cond_tokens <= name_tokens
        if (metadata_hit or semantic_hit) and name not in candidates:
            candidates.append(name)
    return sorted(candidates)[:4]


def branch_mapping_problems(obligations: list[dict],
                            tests: list[dict]) -> list[dict]:
    """Structural metadata-only check that explicit branches are mapped."""
    branch_obs = [
        ob for ob in (obligations or [])
        if isinstance(ob, dict)
        and _text(ob.get("kind")) == "branch"
        and _text(ob.get("id"))
    ]
    if not branch_obs:
        return []
    test_dicts = [t for t in (tests or []) if isinstance(t, dict)]
    mapped: set[str] = set()
    any_metadata = False
    for test in test_dicts:
        covers = _test_covers(test)
        if covers:
            any_metadata = True
            mapped.update(covers)
    if not any_metadata:
        # Legacy/structural suites without covers/intent metadata are not
        # failed by this metadata-only check.
        return []
    groups: list[list[dict]] = []
    by_key: dict[tuple, list[dict]] = {}
    ob_aliases: dict[int, set[str]] = {}
    inv_seen: dict[str, set[tuple]] = {}
    for ob in branch_obs:
        oid = _text(ob.get("id"))
        aliases = {oid}
        inv_id = ""
        if oid.startswith("case:"):
            aliases.add(oid[len("case:"):])
            parts = oid.split(":", 2)
            inv_id = parts[1] if len(parts) > 2 else ""
        raw_aliases = ob.get("aliases")
        if isinstance(raw_aliases, (list, tuple)):
            aliases.update(_text(x) for x in raw_aliases if _text(x))
        info = ob.get("branch_isolation")
        info = info if isinstance(info, dict) else {}
        condition = _text(info.get("condition_text"))
        outcome = _text(info.get("outcome_text"))
        source_ref = _text(info.get("source_ref"))
        key = _semantic_key(condition, outcome) \
            if (condition or outcome) else ("id", oid)
        if inv_id and source_ref.startswith(f"{inv_id}:clause:"):
            seen = inv_seen.setdefault(inv_id, set())
            if key not in seen:
                seen.add(key)
                if len(seen) <= STATEMENT_BRANCH_MAX:
                    aliases.add(f"{inv_id}:branch:{len(seen)}")
        ob_aliases[id(ob)] = aliases
        bucket = by_key.setdefault(key, [])
        if not bucket:
            groups.append(bucket)
        bucket.append(ob)
    problems: list[dict] = []
    seen_problem_ids: set[str] = set()
    for group in groups:
        aliases: set[str] = set()
        for ob in group:
            aliases.update(ob_aliases.get(id(ob), set()))
        if mapped & aliases:
            continue
        oid = _text(group[0].get("id"))
        if oid in seen_problem_ids:
            continue
        seen_problem_ids.add(oid)
        info = group[0].get("branch_isolation")
        info = info if isinstance(info, dict) else {}
        parent_id = ""
        source_ref = _text(info.get("source_ref"))
        if ":clause:" in source_ref:
            parent_id = source_ref
        infos = dict(info)
        infos["parent_id"] = parent_id
        candidates = _candidate_tests_for_branch(
            infos, test_dicts, aliases)
        message = (f"{oid}: no test maps this explicit branch obligation "
                   "via covers/intent")
        if candidates:
            message += (
                f"; existing test(s) {', '.join(candidates)} already match "
                f"this branch by metadata/name: add {oid} to covers/intent "
                "metadata on the matching test instead of adding new behavior")
        problems.append({
            "test": "",
            "rule": "missing_branch_obligation",
            "message": message,
            "obligation_id": oid,
            "family": "branch_isolation",
            "severity": "coverage",
        })
    return problems
