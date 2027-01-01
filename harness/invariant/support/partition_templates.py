"""Generic partition obligations/checkers for explicit public rules.

Obligations are derived only from explicit public contract/invariant text and
fields using generic structural/mathematical vocabulary.  Ambiguous or
unparsed prose yields no obligation (fail closed).  Checkers parse test ASTs,
parametrize rows, and literals with bounded evaluation; they never execute the
target implementation.  Container/row/element isolation remains owned by
``public_predicates`` / ``negative_isolation`` / ``case_obligations`` rather
than being duplicated here.
"""
from __future__ import annotations

import hashlib
import json
import re

from harness.design import contract_eval as ce
from . import constraint_model as cm
from . import public_predicates as pp
from . import validation_grounding as vg
from .partition_checks import check_partition_family, extract_observations

MAX_OBLIGATIONS = 24
MAX_ISSUES = 24
MAX_EVIDENCE = 240
MAX_CANDIDATES = 256

FAMILIES = frozenset({
    "fixed_format", "relation_neighbor", "aggregate_cancellation",
    "graph_order", "numeric_threshold", "threshold_transition",
})
_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError,
           KeyError, AttributeError, IndexError, OverflowError)

_REJECT_RE = re.compile(r"\b(?:raises?|raising|reject(?:s|ed|ing)?|invalid|forbidden|not\s+allowed|not\s+permitted|otherwise|error)\b", re.I)
_REL_EQ_RE = re.compile(r"\b(?:equal|equals|equality|identical|identity|same|compare[sd]?|comparison|match(?:es|ed|ing)?)\b", re.I)
_REL_GROUP_RE = re.compile(r"\b(?:group(?:s|ed|ing)?|grouping|dedup\w*|duplicate\w*|duplicates?|unique|distinct|keyed\s+by|collision\w*)\b", re.I)
_REL_ADJ_RE = re.compile(r"\b(?:adjacent|consecutive|contiguous|neighbou?rs?|next\s+to)\b|\bruns?\b[^.;]{0,40}\b(?:elements?|items?|values?|characters?|chars?|equal|identical|same|consecutive|adjacent)\b|\b(?:elements?|items?|values?|characters?|chars?)\b[^.;]{0,30}\bruns?\b", re.I)
_CASEFOLD_RE = re.compile(r"\bcase[-\s]?insensitive\b|\bcaseless\b|\bcasefold\w*\b|\bignor\w*\s+(?:the\s+)?case\b|\b(?:lower|upper)\s*case\b|\blowercase\b|\buppercase\b", re.I)
_STRIP_RE = re.compile(r"\b(?:trim\w*|strip\w*)\b|\b(?:leading|trailing|surrounding)\s+(?:whitespace|spaces?)\b|\bwhitespace\s+(?:is\s+)?(?:trimmed|stripped|ignored|removed)\b", re.I)
_UNICODE_RE = re.compile(r"\bunicode\s+norm\w*|\bnormali[sz]\w*\b|\b(?:nfc|nfd|nfkc|nfkd)\b|\bcanonical\s+equivalen\w*|\b(?:composed|decomposed)\s+form\b", re.I)
_ASCII_BOUNDARY_RE = re.compile(r"\bascii[-\s]?only\b|\bonly\s+(?:printable\s+)?ascii\b|\bnon[-\s]?ascii\b|\bascii\s+(?:boundary|equivalen\w*)\b", re.I)
_ELEMENT_CONTEXT_RE = re.compile(r"\b(?:elements?|items?|entries?|entry|chars?|characters?|strings?|str|text|tokens?|pairs?|rows?|containers?|lists?|tuples?|sets?|mappings?|collections?|keys?|labels?|names?|letters?|digits?)\b", re.I)
_STR_CONTEXT_RE = re.compile(r"\b(?:strings?|str|text|chars?|characters?|letters?|tokens?|labels?|names?)\b", re.I)
_AGG_RE = re.compile(r"\b(?:sum|sums|summed|total|totals|aggregate|aggregated|aggregates?|net|balance|subtotal)\b", re.I)
_AGG_CANCEL_RE = re.compile(r"\b(?:cancel\w*|zero[-\s]?sum|mixed[-\s]?sign|opposite[-\s]?sign(?:ed|s)?|positive\s+(?:and|or)\s+negative|negative\s+(?:and|or)\s+positive|negatives?\s+(?:and|or)\s+positives?)\b", re.I)
_AGG_RETAIN_RE = re.compile(r"\b(?:retain\w*|keeps?|kept|preserv\w*)\b", re.I)
_ORDER_RE = re.compile(r"\b(?:order|ordered|ordering|precedence|precedes?|predecessors?|before|after|dependenc(?:y|ies)|depends?\s+on|dependent|topological|predecessor|fan-in|prerequisite|dependency)\b", re.I)
_PAIR_RE = re.compile(r"\b(?:pairs?|two[-\s]element|2[-\s]element|two[-\s]tuples?|2[-\s]tuples?|edges?|endpoints?)\b|\(\s*[A-Za-z_]\w*\s*,\s*[A-Za-z_]\w*\s*\)", re.I)
_GRAPH_MULTI_RE = re.compile(r"\b(?:converg\w*|fan[-\s]?in|multiple\s+(?:predecessors?|parents?|inputs?|dependencies)|branching|merge\s+(?:node|point)|diamond)\b", re.I)
_CAP_RE = re.compile(r"\b(?:capacity|threshold|count|limit)\b", re.I)
_TRANSITION_RE = re.compile(r"\b(?:reaches?|reached|hits?|exceeds?|crosses?|once|at\s+(?:full\s+)?(?:capacity|threshold|limit)|resets?|reset|wraps?|rolls?\s+over|overflows?|transitions?|becomes?|turns?|decrements?|increments?)\b", re.I)
_CYCLE_REJECT_RE = re.compile(r"\b(?:cycle|cyclic|acyclic)\b[^.;]{0,80}\b(?:raises?|reject\w*|invalid|error)\b|\b(?:raises?|reject\w*|invalid|error)\b[^.;]{0,80}\b(?:cycle|cyclic)\b", re.I)

def _text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()

def _clauses(text: object) -> list[str]:
    raw = _text(text)
    if not raw:
        return []
    out: list[str] = []
    for part in re.split(r"[;\n]+|(?<=[a-z0-9)])\.\s+(?=[A-Z])", raw):
        part = part.strip(" .")
        if len(part) >= 4 and part not in out:
            out.append(part[:320])
    return out

def _slug(value: object) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _text(value).lower()).strip("_")
    return slug[:44] or "obligation"

def _json_safe(value: object) -> object:
    return pp._json_safe(value)

def _inv_list(invariant: object = None, invariants: object = None) -> list[dict]:
    out: list[dict] = []
    for source in (invariants, invariant):
        if isinstance(source, dict):
            if source not in out:
                out.append(source)
        elif isinstance(source, (list, tuple)):
            for item in source:
                if isinstance(item, dict) and item not in out:
                    out.append(item)
    return out

def _entry_params(entry: dict) -> list[tuple[str, str]]:
    desc: dict[str, str] = {}
    raw = entry.get("parameters")
    if isinstance(raw, dict):
        desc = {str(k): _text(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("name"):
                desc[str(item["name"])] = _text(
                    item.get("description") or item.get("desc") or "")
    names: list[str] = []
    sig = _text(entry.get("signature"))
    if sig:
        try:
            info = ce.signature_info(sig)
            for p in info.get("params") or []:
                if p.get("kind") in ("positional", "positional-only",
                                     "keyword-only"):
                    names.append(str(p.get("name")))
        except _ERRORS:
            pass
    for key in desc:
        if key not in names:
            names.append(key)
    for key in entry.get("parameters") if isinstance(entry.get("parameters"),
                                                     dict) else ():
        if str(key) not in names:
            names.append(str(key))
    return [(name, desc.get(name, "")) for name in names if name]

def _entry_clauses(entry: dict, params: list[tuple[str, str]],
                   invs: list[dict], exports: list[dict] | None = None
                   ) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(text: object, hint: str = "") -> None:
        for clause in _clauses(text):
            key = (clause, hint)
            if key not in seen:
                seen.add(key)
                out.append(key)

    for name, desc in params:
        add(desc, name)
    for field in ("description", "summary", "notes", "behavior", "returns"):
        value = entry.get(field)
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, str):
                add(item)
    rules = entry.get("rules")
    if isinstance(rules, dict):
        for value in rules.values():
            if isinstance(value, str):
                add(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, str):
                        add(item)
    exp_list = exports or [entry]
    for clause in pp.invariant_clauses_for_entry(entry, invs):
        if not _clause_scope_ok(clause, "", entry, exp_list):
            continue
        add(clause)
    return out

def _is_collection_desc(desc: str) -> bool:
    ptype = cm.primary_type(desc)
    if ptype in ("list", "tuple", "set", "dict"):
        return True
    return bool(re.search(
        r"\b(?:entries|items|elements|values|pairs?|rows?|records?|"
        r"container|collection|mapping|sequence|list|tuple|dict|set)\b",
        desc, re.I))

def _is_sequence_desc(desc: str) -> bool:
    if cm.primary_type(desc) in ("list", "tuple", "set", "str"):
        return True
    if cm.container_schema(desc).get("pair"):
        return True
    return bool(re.search(
        r"\b(?:list|tuple|sequence|array|string|str|collection|container|"
        r"iterable)\b", desc, re.I))

def _mentions(text: str, token: str) -> bool:
    return bool(token and re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])",
        text or ""))

def _clause_scope_ok(clause: str, name: str, entry: dict,
                     exports: list[dict]) -> bool:
    if not clause:
        return True
    leaf = _text(entry.get("symbol")).rsplit(".", 1)[-1]
    self_export = _mentions(clause, leaf)
    other_export = False
    for exp in exports:
        if exp is entry:
            continue
        other_leaf = _text(exp.get("symbol")).rsplit(".", 1)[-1]
        if other_leaf != leaf and _mentions(clause, other_leaf):
            other_export = True
            break
    if other_export and not self_export:
        return False
    if not name:
        return True
    params = [p for p, _d in _entry_params(entry) if p != name]
    if any(_mentions(clause, p) for p in params) and not _mentions(
            clause, name):
        return False
    return True

def _explicit_format(entry: dict, clause: str) -> bool:
    if re.search(r"`[^`]{1,120}`", clause or ""):
        return True
    for field in ("format", "formats", "pattern", "patterns", "regex",
                  "regexes", "grammar", "template"):
        if entry.get(field):
            return True
    return bool(re.search(
        r"\[[^\]]+\][+*?]?|\\d|\{\d+(?:,\d*)?\}", clause or ""))

def _is_string_context(desc: str, clause: str) -> bool:
    if cm.primary_type(desc) == "str":
        return True
    schema = cm.container_schema(desc)
    if "str" in (schema.get("pair_element_types") or []):
        return True
    return bool(_STR_CONTEXT_RE.search(f"{desc} {clause}"))

def _is_element_context(desc: str, clause: str) -> bool:
    if _is_string_context(desc, clause):
        return True
    if cm.primary_type(desc) in ("list", "tuple", "set", "dict"):
        return True
    return bool(_ELEMENT_CONTEXT_RE.search(f"{desc} {clause}"))

def _resolve_param(param_names: list[str], desc_map: dict[str, str],
                   clause: str, *, hint: str = "",
                   collection_only: bool = False,
                   allow_multi_first: bool = False) -> str | None:
    if hint and hint in desc_map:
        return hint
    hits = [name for name in param_names
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}"
                         r"(?![A-Za-z0-9_])", clause)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        coll = [n for n in hits if _is_collection_desc(desc_map.get(n, ""))]
        if len(coll) == 1:
            return coll[0]
        return hits[0] if allow_multi_first else None
    if len(param_names) == 1:
        return param_names[0]
    if collection_only:
        coll = [n for n in param_names
                if _is_collection_desc(desc_map.get(n, ""))]
        if len(coll) == 1:
            return coll[0]
    return None


# ---------------------------------------------------------------------------
# Fixed-format parsing/generation and isolation
# ---------------------------------------------------------------------------

def _parse_quantifier(pattern: str, idx: int) -> tuple[int, int, int] | None:
    if idx >= len(pattern):
        return 1, 1, idx
    ch = pattern[idx]
    if ch == "+":
        return 1, 2, idx + 1
    if ch in "*?":
        return 0, 0, idx
    if ch != "{":
        return 1, 1, idx
    match = re.match(r"\{(\d+)(?:,(\d*))?\}", pattern[idx:])
    if not match:
        return None
    lo = int(match.group(1))
    if match.group(2) is None:
        hi = lo
    elif match.group(2) == "":
        lo, hi = lo, lo + 1
    else:
        hi = int(match.group(2))
    if lo < 1 or hi < lo or hi > 8:
        return None
    return lo, hi, idx + len(match.group(0))

def _parse_format_tokens(pattern: str) -> list[dict] | None:
    if not pattern or len(pattern) > 200:
        return None
    tokens: list[dict] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if pattern.startswith("\\d", i):
            tokens.append({"kind": "class", "inner": "0-9", "lo": 1,
                           "hi": 1})
            i += 2
        elif ch == "[":
            end = pattern.find("]", i + 1)
            if end < 0:
                return None
            inner = pattern[i + 1:end]
            if not inner or any(c in inner for c in "[]\\^"):
                return None
            quant = _parse_quantifier(pattern, end + 1)
            if quant is None:
                return None
            lo, hi, i = quant
            tokens.append({"kind": "class", "inner": inner, "lo": lo,
                           "hi": hi})
        elif ch == "\\":
            if i + 1 >= len(pattern):
                return None
            literal = pattern[i + 1]
            tokens.append({"kind": "literal", "char": literal, "lo": 1,
                           "hi": 1})
            i += 2
        elif ch in "()|^$*+?{}":
            return None
        elif ch in ".^$":
            return None
        else:
            tokens.append({"kind": "literal", "char": ch, "lo": 1, "hi": 1})
            i += 1
        if tokens and tokens[-1]["kind"] == "literal":
            if i < len(pattern) and pattern[i] in "*+?{":
                return None
    if not tokens:
        return None
    for idx, tok in enumerate(tokens):
        if tok["kind"] == "literal" and not tok["char"].isalnum():
            before = tokens[idx - 1]["kind"] if idx > 0 else ""
            after = tokens[idx + 1]["kind"] if idx + 1 < len(tokens) else ""
            tok["separator"] = bool(before == "class" and after == "class")
        else:
            tok["separator"] = False
    return tokens

def _class_chars(inner: str) -> list[str]:
    out: list[str] = []
    for ch in "1A0aB2bZ9z":
        try:
            if re.fullmatch(f"[{inner}]", ch):
                out.append(ch)
        except re.error:
            return []
    return out or []

def _eval_all(preds: list[pp.Predicate], value: object) -> bool:
    return all(pp.evaluate_predicate(pred, value) is True for pred in preds)

def _build_fixed_spec(param: str, pattern: str,
                      preds: list[pp.Predicate]) -> dict | None:
    tokens = _parse_format_tokens(pattern)
    if not tokens:
        return None
    if sum(1 for p in preds if p.kind == "fixed_format") != 1:
        return None
    choices: list[list[tuple[str, list[tuple[int, str]]]]] = []
    for tok in tokens:
        if tok["kind"] == "literal":
            choices.append([(tok["char"], [(0, tok["char"])]
                             if tok.get("separator") else [])])
            continue
        chars = _class_chars(tok["inner"])
        if not chars:
            return None
        variants: list[tuple[str, list[tuple[int, str]]]] = []
        for width in range(tok["lo"], tok["hi"] + 1):
            for ch in chars[:3]:
                variants.append((ch * width, []))
        choices.append(variants)
    witness: str | None = None
    chosen: list[int] = []
    tries = 0

    def dfs(idx: int, pieces: list[str], chosen_widths: list[int]) -> bool:
        nonlocal tries, witness, chosen
        if tries >= MAX_CANDIDATES:
            return False
        if idx == len(choices):
            tries += 1
            candidate = "".join(pieces)
            if candidate and _eval_all(preds, candidate):
                witness = candidate
                chosen = list(chosen_widths)
                return True
            return False
        for text, _rel_positions in choices[idx]:
            pieces.append(text)
            chosen_widths.append(len(text))
            if dfs(idx + 1, pieces, chosen_widths):
                return True
            chosen_widths.pop()
            pieces.pop()
        return False

    if not dfs(0, [], []) or witness is None or len(chosen) != len(tokens):
        return None
    sep_positions: list[tuple[int, str]] = []
    pos = 0
    for tok, width in zip(tokens, chosen):
        if tok["kind"] == "literal":
            if tok.get("separator"):
                sep_positions.append((pos, tok["char"]))
            pos += 1
        else:
            pos += width
    if pos != len(witness) or not sep_positions:
        return None
    target = next(p for p in preds if p.kind == "fixed_format")
    others = [p for p in preds if p is not target]

    def isolating(value: str) -> bool:
        return (pp.evaluate_predicate(target, value) is False
                and all(pp.evaluate_predicate(p, value) is True
                        for p in others))

    negatives: list[dict] = []
    for sep_pos, sep in sep_positions:
        for wrong in list(";!-. _/:,|x0") + [chr(c) for c in range(35, 48)]:
            if wrong == sep:
                continue
            cand = witness[:sep_pos] + wrong + witness[sep_pos + 1:]
            if isolating(cand):
                negatives.append({"kind": "wrong_separator_char",
                                  "value": cand, "position": sep_pos,
                                  "expected": sep, "actual": wrong})
                break
        if any(n["kind"] == "wrong_separator_char" for n in negatives):
            break
    for sep_pos, sep in sep_positions:
        stripped = witness[:sep_pos] + witness[sep_pos + 1:]
        targets = sorted(range(len(witness)),
                         key=lambda k: (abs(k - sep_pos), k))
        for new_pos in targets:
            if new_pos == sep_pos:
                continue
            cand = stripped[:new_pos] + sep + stripped[new_pos:]
            if cand != witness and isolating(cand):
                negatives.append({"kind": "wrong_separator_position",
                                  "value": cand, "position": new_pos,
                                  "expected": sep})
                break
        if any(n["kind"] == "wrong_separator_position" for n in negatives):
            break
    if not negatives:
        return None
    kinds = sorted({n["kind"] for n in negatives})
    return {
        "template": "separator_isolation", "param": param,
        "pattern": pattern, "witness": witness,
        "separators": [{"position": pos, "char": ch}
                       for pos, ch in sep_positions],
        "required_kinds": kinds, "negatives": negatives,
        "predicates": [p.to_dict() for p in preds],
    }


# ---------------------------------------------------------------------------
# Obligation derivation
# ---------------------------------------------------------------------------

def _add_obligation(out: list[dict], seen: set[str], *, family: str,
                    symbol: str, param: str, requirement: str,
                    spec: dict, evidence: str, severity: str) -> None:
    spec = _json_safe(spec)  # type: ignore[assignment]
    digest_src = json.dumps(
        {"family": family, "symbol": symbol, "param": param, "spec": spec},
        sort_keys=True, default=str)
    digest = hashlib.sha1(digest_src.encode("utf-8")).hexdigest()[:8]
    oid = f"partition:{family}:{_slug(symbol + '_' + param)}_{digest}"
    if oid in seen:
        return
    seen.add(oid)
    hard = severity == "blocking"
    out.append({
        "id": oid, "kind": "partition", "family": family,
        "symbol": symbol, "parameter": param,
        "requirement": requirement[:300], "spec": spec,
        "families": [{"family": f"partition:{family}",
                      "partition_family": family, "param": param}],
        "evidence": _text(evidence)[:MAX_EVIDENCE],
        "severity": severity, "hard_blocking": hard,
        "advisory": not hard,
    })

def _domain_for(entry: dict, invs: list[dict]):
    try:
        return vg.extract_validation_domain(entry, invs)
    except _ERRORS:
        return None

def _rejects_outside(entry: dict, domain, desc: str,
                     clauses: list[tuple[str, str]]) -> bool:
    if entry.get("raises"):
        return True
    if domain is not None and getattr(domain, "rejection_clauses", ()):
        return True
    joined = " ".join([desc or ""] + [c for c, _h in clauses])
    return bool(_REJECT_RE.search(joined))

def _derive_fixed(entry: dict, symbol: str, params: list[tuple[str, str]],
                  domain, out: list[dict], seen: set[str],
                  exports: list[dict] | None = None) -> None:
    if domain is None:
        return
    for name, desc in params:
        preds = list(domain.predicates_for(name))
        fixed = [p for p in preds if p.kind == "fixed_format"]
        if len(fixed) != 1:
            continue
        fp = fixed[0]
        if not _clause_scope_ok(fp.clause, name, entry, exports or [entry]):
            continue
        pattern = str(fp.get("pattern") or "")
        if not _explicit_format(entry, fp.clause or desc):
            continue
        spec = _build_fixed_spec(name, pattern, preds)
        if not spec:
            continue
        kinds = " and ".join(k.replace("_", " ") for k in spec["required_kinds"])
        _add_obligation(
            out, seen, family="fixed_format", symbol=symbol, param=name,
            requirement=(f"{name}: include isolating negative case(s) for "
                         f"{kinds} of explicit format {pattern}"),
            spec=spec, evidence=fp.clause or desc, severity="blocking")

def _derive_relation(symbol: str, params: list[tuple[str, str]],
                     clauses: list[tuple[str, str]], out: list[dict],
                     seen: set[str]) -> None:
    desc_map = dict(params)
    names = [n for n, _d in params]
    records: dict[str, dict] = {}
    for clause, hint in clauses:
        cleaned = re.sub(r"\bsame\s+(?:length|size|type|shape)\b", " ",
                         clause, flags=re.I)
        eq = bool(_REL_EQ_RE.search(cleaned))
        group = bool(_REL_GROUP_RE.search(cleaned))
        param = _resolve_param(names, desc_map, clause, hint=hint,
                               allow_multi_first=True)
        if not param:
            continue
        desc = desc_map.get(param, "")
        if not _is_element_context(desc, cleaned):
            continue
        adj = bool(_REL_ADJ_RE.search(cleaned)) and _is_sequence_desc(desc)
        if not (eq or group or adj):
            continue
        rec = records.setdefault(param, {
            "string": False, "adj": False, "kinds": set(),
            "clauses": [], "desc": desc})
        rec["string"] = rec["string"] or _is_string_context(desc, cleaned)
        rec["adj"] = rec["adj"] or adj
        if eq:
            rec["kinds"].add("equality")
        if group:
            rec["kinds"].add("grouping")
        if adj:
            rec["kinds"].add("adjacency")
        rec["clauses"].append(cleaned)
    for param in sorted(records):
        rec = records[param]
        kinds = ["exact_equal", "exact_distinct"]
        if rec["string"]:
            text = " ".join([rec["desc"]] + rec["clauses"])
            for kind, rx in (("casefold", _CASEFOLD_RE), ("strip", _STRIP_RE),
                             ("unicode_normalization", _UNICODE_RE),
                             ("ascii_vs_non_ascii", _ASCII_BOUNDARY_RE)):
                if rx.search(text) and kind not in kinds:
                    kinds.append(kind)
        spec = {
            "template": "relation_neighbor", "param": param,
            "string_context": bool(rec["string"]),
            "relation_kinds": sorted(rec["kinds"]),
            "boundary_kinds": kinds,
            "adjacency_required": bool(rec["adj"]),
        }
        req = (f"{param}: include linked relation pair(s) for exact "
               f"equality/distinctness")
        extra = [k.replace("_", " ") for k in kinds
                 if k not in ("exact_equal", "exact_distinct")]
        if extra:
            req += " and stated boundaries: " + ", ".join(extra)
        if rec["adj"]:
            req += " and adjacent vs non-adjacent element pairs"
        _add_obligation(
            out, seen, family="relation_neighbor", symbol=symbol,
            param=param, requirement=req, spec=spec,
            evidence=rec["clauses"][0], severity="warning")

def _agg_result_key(clause: str) -> str:
    patterns = (
        r"['\"`]([A-Za-z_][A-Za-z0-9_]*)['\"`]\s+(?:key|field|entry)\b",
        r"\b(?:key|field|slot|entry)\s+(?:named\s+|called\s+)"
        r"['\"`]?([A-Za-z_][A-Za-z0-9_]*)['\"`]?",
        r"\b(?:key|field|slot|entry)\s+['\"`]([A-Za-z_][A-Za-z0-9_]*)['\"`]",
        r"\b(?:retain\w*|keeps?|kept|preserv\w*|include\w*)\s+"
        r"(?:the\s+)?(?:zero(?:-result)?\s+)?(?:key|field)?\s*"
        r"['\"`]([A-Za-z_][A-Za-z0-9_]*)['\"`]",
    )
    for pat in patterns:
        m = re.search(pat, clause, re.I)
        if m:
            return m.group(1)
    return ""

def _derive_aggregate(symbol: str, params: list[tuple[str, str]],
                      clauses: list[tuple[str, str]], out: list[dict],
                      seen: set[str]) -> None:
    desc_map = dict(params)
    names = [n for n, _d in params]
    records: dict[str, dict] = {}
    for clause, hint in clauses:
        low = clause.lower()
        semantic = bool(
            _AGG_RE.search(clause) or _AGG_CANCEL_RE.search(clause)
            or _AGG_RETAIN_RE.search(clause) or _agg_result_key(clause)
            or re.search(r"\b(?:negative|empty)\b|\b(?:zero|0)\b", low))
        if not semantic:
            continue
        param = _resolve_param(names, desc_map, clause, hint=hint,
                               collection_only=True)
        if not param or not _is_collection_desc(desc_map.get(param, "")):
            continue
        rec = records.setdefault(param, {
            "clauses": [], "result_key": "", "empty": False, "agg": False,
            "negative_only": False, "mixed_zero": False, "zero": False})
        rec["clauses"].append(clause)
        if _AGG_RE.search(clause):
            rec["agg"] = True
        key = _agg_result_key(clause)
        if key and not rec["result_key"]:
            rec["result_key"] = key
        if _AGG_CANCEL_RE.search(clause) or re.search(
                r"\bnegative\w*\b[^.;]{0,60}\bpositive\w*\b|"
                r"\bpositive\w*\b[^.;]{0,60}\bnegative\w*\b", low):
            rec["mixed_zero"] = True
        if re.search(r"\bempty\b[^.;]{0,60}\b(?:zero|0|total|sum)\b|"
                     r"\b(?:zero|total|sum)\b[^.;]{0,40}\bempty\b", low):
            rec["empty"] = True
        if re.search(r"\b(?:negative[-\s]+only|only\s+negatives?|"
                     r"all\s+(?:values\s+)?negatives?)\b", low):
            rec["negative_only"] = True
        if re.search(r"\b(?:zero|0)\b", low) or _AGG_RETAIN_RE.search(
                clause):
            rec["zero"] = True
    for param in sorted(records):
        rec = records[param]
        if not (rec["agg"] or rec["mixed_zero"] or rec["empty"]
                or rec["negative_only"] or rec["result_key"]):
            continue
        spec = {
            "template": "aggregate_cancellation", "param": param,
            "require_mixed_sign_zero": bool(rec["mixed_zero"]),
            "require_zero_sum": bool(rec["zero"] and not rec["mixed_zero"]),
            "require_aggregation_case": True,
            "result_key": rec["result_key"], "requires_empty": rec["empty"],
            "requires_negative_only": rec["negative_only"],
            "require_linked_assertion": True,
        }
        if rec["mixed_zero"]:
            req = (f"{param}: include a linked assert over a mixed-sign "
                   f"cancellation group summing to zero")
        elif rec["zero"] or rec["result_key"]:
            req = (f"{param}: include a linked assert over an aggregation "
                   f"result")
        else:
            req = (f"{param}: include a linked assert over a non-empty "
                   f"aggregation input")
        if rec["result_key"]:
            req += f" checking retained result key {rec['result_key']!r}"
        if rec["empty"]:
            req += "; include an empty-group zero-total case"
        if rec["negative_only"]:
            req += "; include a negative-only group case"
        _add_obligation(
            out, seen, family="aggregate_cancellation", symbol=symbol,
            param=param, requirement=req, spec=spec,
            evidence=rec["clauses"][0], severity="warning")

def _pair_context(entry: dict, desc: str, clause: str,
                  param: str) -> bool:
    if not param or not _is_collection_desc(desc):
        return False
    schema = cm.container_schema(desc)
    if schema.get("pair") or schema.get("pair_names") or _PAIR_RE.search(desc):
        return True
    head = re.split(r"\breturns?\b|\breturning\b", clause or "",
                    maxsplit=1, flags=re.I)[0]
    return bool(_PAIR_RE.search(head)
                and re.search(rf"(?<![A-Za-z0-9_]){re.escape(param)}"
                              r"(?![A-Za-z0-9_])", head))

def _derive_graph(entry: dict, symbol: str, params: list[tuple[str, str]],
                  clauses: list[tuple[str, str]], out: list[dict],
                  seen: set[str]) -> None:
    desc_map = dict(params)
    names = [n for n, _d in params]
    records: dict[str, dict] = {}
    for clause, hint in clauses:
        order_text = re.sub(r"\bordered\s+pairs?\b", "pairs", clause,
                            flags=re.I)
        if not _ORDER_RE.search(order_text):
            continue
        pair_params = [n for n in names
                       if _pair_context(entry, desc_map.get(n, ""), "", n)]
        if not _PAIR_RE.search(clause) and not (
                hint and _pair_context(entry, desc_map.get(hint, ""), "",
                                       hint)) and len(pair_params) != 1:
            continue
        param = _resolve_param(names, desc_map, clause, hint=hint,
                               collection_only=True)
        if not param:
            if len(pair_params) == 1:
                param = pair_params[0]
        if not param:
            continue
        if not _pair_context(entry, desc_map.get(param, ""), clause, param):
            continue
        rec = records.setdefault(param, {
            "clauses": [], "cycle": False, "multi": False,
            "desc": desc_map.get(param, "")})
        rec["clauses"].append(clause)
    for param in sorted(records):
        rec = records[param]
        for clause, hint in clauses:
            if _resolve_param(names, desc_map, clause, hint=hint,
                              collection_only=True) != param:
                continue
            if _CYCLE_REJECT_RE.search(clause):
                rec["cycle"] = True
            if _GRAPH_MULTI_RE.search(clause):
                rec["multi"] = True
        spec = {
            "template": "graph_order", "param": param,
            "require_ordering_assertion": True,
            "require_multiple_predecessors": bool(rec["multi"]),
            "require_cycle_negative": bool(rec["cycle"]),
        }
        if rec["multi"]:
            spec["fanin_min"] = 2
        req = (f"{param}: include a non-trivial acyclic pair graph with a "
               f"linked ordering assertion")
        if rec["multi"]:
            req += "; cover explicitly stated convergent fan-in"
        if rec["cycle"]:
            req += "; include an explicit cycle negative case"
        _add_obligation(
            out, seen, family="graph_order", symbol=symbol, param=param,
            requirement=req, spec=spec, evidence=rec["clauses"][0],
            severity="warning")

def _boundary_values(bound: float, inclusive: bool, side: str,
                     integral: bool) -> list[dict]:
    delta = 1.0 if integral else 0.5
    if integral:
        delta = 1.0
    lo_val = bound - delta
    hi_val = bound + delta
    if side == "lower":
        cats = [
            {"name": "below", "value": lo_val, "valid": False},
            {"name": "at", "value": bound, "valid": bool(inclusive)},
            {"name": "above", "value": hi_val, "valid": True},
        ]
    else:
        cats = [
            {"name": "below", "value": lo_val, "valid": True},
            {"name": "at", "value": bound, "valid": bool(inclusive)},
            {"name": "above", "value": hi_val, "valid": False},
        ]
    return [{"name": c["name"],
             "value": int(c["value"]) if integral else float(c["value"]),
             "valid": c["valid"]} for c in cats]

def _derive_numeric(entry: dict, symbol: str, params: list[tuple[str, str]],
                    domain, clauses: list[tuple[str, str]],
                    out: list[dict], seen: set[str],
                    exports: list[dict] | None = None) -> None:
    if domain is None:
        return
    single_param = len(params) == 1
    for name, desc in params:
        if cm.primary_type(desc) not in ("int", "float"):
            continue
        preds = list(domain.predicates_for(name))
        bounds: list[dict] = []
        integral = any(p.kind == "numeric_integral" for p in preds) or (
            cm.primary_type(desc) == "int")
        for pred in preds:
            if pred.kind not in ("numeric_min", "numeric_max"):
                continue
            if pred.param != name and not (
                    single_param and not pred.param):
                continue
            if not _clause_scope_ok(pred.clause, name, entry,
                                    exports or [entry]):
                continue
            side = "lower" if pred.kind == "numeric_min" else "upper"
            bound = float(pred.get("bound"))
            inclusive = bool(pred.get("inclusive", True))
            if min(abs(bound), abs(bound - round(bound))) > 1e-9:
                integral = False
            bounds.append({
                "side": side, "bound": bound, "inclusive": inclusive,
                "categories": _boundary_values(bound, inclusive, side,
                                               integral)})
        if not bounds:
            continue
        spec = {
            "template": "numeric_threshold", "param": name,
            "bounds": bounds,
            "rejects_outside": _rejects_outside(entry, domain, desc,
                                                clauses),
            "require_below_at_above": True,
        }
        req = (f"{name}: include below/at/above explicit threshold cases "
               f"for bound(s) "
               + ", ".join(f"{b['side']} {b['bound']:g}"
                           for b in bounds))
        _add_obligation(
            out, seen, family="numeric_threshold", symbol=symbol,
            param=name, requirement=req, spec=spec,
            evidence=preds[0].clause if preds else desc,
            severity="blocking")

def _explicit_threshold_bound(clause: str) -> float | None:
    bounds = cm.numeric_bounds(clause)
    if bounds:
        return float(bounds[0][1])
    m = re.search(
        r"\b(?:reaches?|hits?|at|capacity|threshold|bound|count)"
        r"\s*(?:of|is|=|:|to)?\s*(-?\d+(?:\.\d+)?)\b", clause, re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None

def _derive_transitions(symbol: str, params: list[tuple[str, str]],
                        clauses: list[tuple[str, str]], out: list[dict],
                        seen: set[str]) -> None:
    desc_map = dict(params)
    names = [n for n, _d in params]
    records: dict[str, dict] = {}
    for clause, hint in clauses:
        if not (_CAP_RE.search(clause) and _TRANSITION_RE.search(clause)):
            continue
        bound = _explicit_threshold_bound(clause)
        if bound is None:
            continue
        param = _resolve_param(names, desc_map, clause, hint=hint)
        if not param:
            continue
        if cm.primary_type(desc_map.get(param, "")) not in ("int", "float"):
            continue
        rec = records.setdefault(param, {"clauses": [], "bound": bound})
        rec["clauses"].append(clause)
    for param in sorted(records):
        rec = records[param]
        bound = float(rec["bound"])
        desc = desc_map.get(param, "")
        integral = bound.is_integer() and (
            cm.primary_type(desc) == "int" or not cm.primary_type(desc))
        side = "upper"
        if re.search(r"\b(?:minimum|at\s+least)\b", rec["clauses"][0], re.I):
            side = "lower"
        spec = {
            "template": "threshold_transition", "param": param,
            "bound": int(bound) if integral else bound,
            "categories": _boundary_values(bound, True, side, integral),
            "require_linked_assertion": True,
        }
        _add_obligation(
            out, seen, family="threshold_transition", symbol=symbol,
            param=param,
            requirement=(f"{param}: include below/at/above values with linked "
                         f"assertions for explicit count/capacity transition "
                         f"at {bound:g}"),
            spec=spec, evidence=rec["clauses"][0], severity="warning")

def derive_partition_obligations(contract: object, invariant: object = None,
                                 invariants: object = None, *,
                                 max_items: int = MAX_OBLIGATIONS) -> list[dict]:
    """Derive generic partition obligations from explicit public rules."""
    if not isinstance(contract, dict):
        return []
    invs = _inv_list(invariant, invariants)
    out: list[dict] = []
    seen: set[str] = set()
    exports = [e for e in (contract.get("exports") or [])
               if isinstance(e, dict)]
    for entry in exports:
        symbol = f"{_text(entry.get('module'))}:{_text(entry.get('symbol'))}"
        params = _entry_params(entry)
        if not params:
            continue
        clauses = _entry_clauses(entry, params, invs, exports)
        domain = _domain_for(entry, invs)
        _derive_fixed(entry, symbol, params, domain, out, seen, exports)
        _derive_relation(symbol, params, clauses, out, seen)
        _derive_aggregate(symbol, params, clauses, out, seen)
        _derive_graph(entry, symbol, params, clauses, out, seen)
        _derive_numeric(entry, symbol, params, domain, clauses, out, seen,
                        exports)
        _derive_transitions(symbol, params, clauses, out, seen)
    out.sort(key=lambda ob: ob["id"])
    cap = max(1, min(int(max_items), MAX_OBLIGATIONS))
    return out[:cap]

def partition_coverage_problems(tests: list[dict], contract: object = None,
                                invariants: object = None,
                                invariant: object = None,
                                features: dict | None = None) -> dict:
    """Validate generic partition-family obligations for a test suite."""
    feats = features if isinstance(features, dict) else {}
    disabled = any(feats.get(k) is False for k in (
        "partition_coverage", "partition_templates", "partition"))
    if disabled:
        return {"ok": True, "blocking": [], "warnings": [],
                "stats": {"disabled": True, "obligations": 0,
                          "satisfied": 0, "missing": 0,
                          "blocking": 0, "warnings": 0},
                "obligations": []}
    invs = _inv_list(invariant, invariants)
    max_items = int(feats.get("partition_max_obligations")
                    or MAX_OBLIGATIONS)
    obligations = derive_partition_obligations(
        contract, invariants=invs, max_items=max_items)
    observations, obs_stats = extract_observations(
        tests if isinstance(tests, list) else [], contract)
    blocking: list[dict] = []
    warnings: list[dict] = []
    satisfied = 0
    for ob in obligations:
        detail = check_partition_family(ob, observations, contract=contract)
        if detail is None:
            satisfied += 1
            continue
        hard = bool(ob.get("hard_blocking"))
        item = {
            "test": "", "rule": ("missing_partition_obligation" if hard
                                 else "partition_obligation_warning"),
            "message": f"{ob.get('id')}: {detail}",
            "obligation_id": str(ob.get("id") or ""),
            "family": str(ob.get("family") or ""),
            "symbol": str(ob.get("symbol") or ""),
            "parameter": str(ob.get("parameter") or ""),
            "severity": "blocking" if hard else "coverage",
            "hard_blocking": hard,
        }
        (blocking if hard else warnings).append(item)
    blocking = blocking[:MAX_ISSUES]
    warnings = warnings[:MAX_ISSUES]
    stats = {
        **obs_stats,
        "obligations": len(obligations), "satisfied": satisfied,
        "missing": len(obligations) - satisfied,
        "blocking": len(blocking), "warnings": len(warnings),
        "disabled": False,
    }
    return {"ok": not blocking, "blocking": blocking,
            "warnings": warnings, "stats": stats,
            "obligations": obligations}

def render_partition_card(obligations: object = None, *,
                          max_chars: int = 2200) -> str:
    """Render compact deterministic partition-obligation prompt card."""
    items = [ob for ob in obligations or [] if isinstance(ob, dict)] \
        if isinstance(obligations, (list, tuple)) else []
    if not items:
        return ""
    header = ("PARTITION COVERAGE OBLIGATIONS (explicit public rules; cover "
              "required families with isolating rows and linked assertions):")
    lines = [header]
    for ob in items:
        oid = str(ob.get("id") or "")
        req = _text(ob.get("requirement"))
        hard = bool(ob.get("hard_blocking"))
        tag = "required" if hard else "advisory"
        lines.append(f"- [{oid}] ({tag}) {req}")
    text = "\n".join(lines) + "\n"
    if len(text) <= max_chars:
        return text
    manifest = ("PARTITION OBLIGATION IDS: " + ", ".join(
        str(ob.get("id") or "") for ob in items))
    if max_chars <= len(header) + 1:
        return header[:max_chars]
    room = max(0, max_chars - len(header) - 1)
    if len(manifest) <= room:
        return header + "\n" + manifest[:room]
    body = text[len(header) + 1:]
    return header + "\n" + body[:max_chars - len(header) - 1]