"""Typed public validation predicates with conservative extraction/evaluation.

A closed predicate model is extracted from explicit generic public contract
parameter descriptions, invariant statements, and raises/rejection clauses.
Unsupported/ambiguous prose yields no predicate and is reported as unmodeled.
Concrete evaluation is tri-state (True/False/None = undecidable).  Only generic
structural/mathematical vocabulary is interpreted; no domain nouns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from . import constraint_model as cm
from . import contract_words as cw
from . import format_grammar as fg

MAX_CLAUSE_CHARS = 320
MAX_GRAMMAR_CHARS = fg.MAX_GRAMMAR_CHARS
PREDICATE_KINDS = frozenset({
    "type", "not_bool", "container_outer", "container_element",
    "container_arity", "non_empty", "not_blank", "length_min", "length_max",
    "length_exact", "charset", "no_whitespace", "no_leading_zero",
    "numeric_min", "numeric_max", "numeric_integral", "fixed_format",
})
_TYPE_WORD_RE = re.compile(
    r"\b(lists?|tuples?|dicts?|sets?|strs?|strings?|ints?|integers?|"
    r"floats?|bools?|booleans?|none|null)\b", re.I)
_NONE_ALLOWED_RE = re.compile(
    r"\b(?:nullable|null|optional)\b|\bnone\s+or\b|\bor\s+none\b|"
    r"\bmay\s+be\s+none\b", re.I)
_NOT_BOOL_RE = re.compile(
    r"\(\s*not\s+bool\s*\)|\bnot\s+(?:a\s+)?bool\b|"
    r"\bbools?\s+(?:are\s+|is\s+)?(?:rejected|excluded|disallowed|"
    r"not\s+allowed|not\s+permitted|invalid)\b|\bnon[-\s]?bool\b|"
    r"\bno\s+bools?\b", re.I)
_GRAMMAR_CUE_RE = re.compile(
    r"\b(?:format|form|grammar|pattern|template|regex)\b|"
    r"\b(?:separated|delimited|joined|split|divided)\s+by\b|"
    r"\b(?:separator|delimiter)\b|"
    r"\b(?:dot|period|hyphen|dash|colon|slash|comma|underscore|pipe)"
    r"[-\s](?:separated|delimited)\b|"
    r"\boptional\s+(?:leading|trailing|prefix|suffix)\b|"
    r"\boptional\s+['\"`]|\b(?:leading|trailing)\s+['\"`]|"
    r"\b(?:prefix|suffix)\s+['\"`]", re.I)
_RELATION_CUE_RE = re.compile(
    r"\b[a-z_][a-z0-9_]*\s*(?:<=|>=|<|>)\s*[a-z_][a-z0-9_]*\b", re.I)
_TYPE_WORDS = (r"lists?|tuples?|dicts?|sets?|strs?|strings?|ints?|"
               r"integers?|floats?|bools?|booleans?")
_CHARSET_CHECKS = {
    "ascii_digits": lambda c: "0" <= c <= "9",
    "ascii_letters": lambda c: ("A" <= c <= "Z") or ("a" <= c <= "z"),
    "ascii_lower": lambda c: "a" <= c <= "z",
    "ascii_upper": lambda c: "A" <= c <= "Z",
    "ascii_alnum": lambda c: (
        ("0" <= c <= "9") or ("A" <= c <= "Z") or ("a" <= c <= "z")),
    "ascii_printable": lambda c: 32 <= ord(c) <= 126,
}


@dataclass(frozen=True)
class Predicate:
    kind: str
    params: tuple[tuple[str, object], ...] = ()
    clause: str = ""
    param: str = ""
    def get(self, key: str, default: object = None) -> object:
        for name, value in self.params:
            if name == key:
                return value
        return default

    def to_dict(self) -> dict:
        return {"kind": self.kind, "param": self.param,
                "params": {k: _json_safe(v) for k, v in self.params},
                "clause": self.clause}
    def render(self) -> str:
        body = ", ".join(f"{k}={_render_value(v)}" for k, v in self.params
                         if k != "bounded")
        label = self.kind + (f"[{self.param}]" if self.param else "")
        return f"{label}({body})" if body else label
def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted((_json_safe(v) for v in value), key=repr)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(
            value.items(), key=lambda kv: str(kv[0]))}
    return repr(value)

def _render_value(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)):
        inner = ", ".join(_render_value(v) for v in value)
        return f"({inner})" if isinstance(value, tuple) else f"[{inner}]"
    return repr(value)


def _hashable(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _hashable(v)) for k, v in value.items()))
    return value


def make_predicate(kind: str, *, clause: str = "", param: str = "",
                   **params: object) -> Predicate:
    if kind not in PREDICATE_KINDS:
        raise ValueError(f"unknown predicate kind: {kind!r}")
    items = tuple(sorted((str(k), _hashable(v)) for k, v in params.items()))
    return Predicate(kind=kind, params=items,
                     clause=str(clause or "")[:MAX_CLAUSE_CHARS],
                     param=str(param or ""))


def _matches_type(value: object, typ: str) -> bool | None:
    if typ in ("none", "null"):
        return value is None
    if value is None:
        return False
    if typ == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if typ == "float":
        return isinstance(value, (int, float))
    checks = {"int": int, "str": str, "list": list, "tuple": tuple,
              "dict": dict, "set": set}
    cls = checks.get(typ)
    return isinstance(value, cls) if cls is not None else None


def _type_matches_any(value: object, types: tuple) -> bool | None:
    decisions = [_matches_type(value, str(t)) for t in types]
    if any(d is True for d in decisions):
        return True
    return None if any(d is None for d in decisions) else False


def _sized(value: object) -> bool:
    return isinstance(value, (str, bytes, list, tuple, dict, set))


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str):
    try:
        return re.compile(pattern)
    except re.error:
        return None


def evaluate_predicate(predicate: Predicate, value: object) -> bool | None:
    """Evaluate one predicate over a concrete value (True/False/None)."""
    k = predicate.kind
    if k == "type":
        types = tuple(predicate.get("types") or ())
        if value is None and predicate.get("allow_none"):
            return True
        return _type_matches_any(value, types) if types else None
    if k == "not_bool":
        return not isinstance(value, bool)
    if k == "container_outer":
        if not isinstance(value, (list, tuple, set, dict)):
            return False
        return _type_matches_any(value, tuple(predicate.get("types") or ()))
    if k == "container_element":
        return _eval_container_element(predicate, value)
    if k == "container_arity":
        return _eval_container_arity(predicate, value)
    if k == "non_empty":
        return (len(value) > 0) if _sized(value) else None
    if k == "not_blank":
        return bool(value.strip()) if isinstance(value, (str, bytes)) else None
    if k in ("length_min", "length_max", "length_exact"):
        if not _sized(value):
            return None
        bound = int(predicate.get("value"))
        if k == "length_min":
            return len(value) >= bound
        return len(value) <= bound if k == "length_max" else len(value) == bound
    if k == "charset":
        if not isinstance(value, str):
            return None
        check = _CHARSET_CHECKS.get(str(predicate.get("charset") or ""))
        return all(check(ch) for ch in value) if check else None
    if k == "no_whitespace":
        if isinstance(value, str):
            return not any(ch.isspace() for ch in value)
        if isinstance(value, bytes):
            return not any(chr(b).isspace() for b in value)
        return None
    if k == "no_leading_zero":
        return (not bool(re.search(r"(?<!\d)0\d", value))
                if isinstance(value, str) else None)
    if k in ("numeric_min", "numeric_max"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        bound = float(predicate.get("bound"))
        inc = bool(predicate.get("inclusive", True))
        if k == "numeric_min":
            return value >= bound if inc else value > bound
        return value <= bound if inc else value < bound
    if k == "numeric_integral":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, float):
            return value == value and value not in (
                float("inf"), float("-inf")) and value.is_integer()
        return None
    if k == "fixed_format":
        if not isinstance(value, str):
            return None
        regex = _compile_pattern(str(predicate.get("pattern") or ""))
        return regex.fullmatch(value) is not None if regex else None
    return None


def _eval_container_element(predicate: Predicate, value: object) -> bool | None:
    types = tuple(predicate.get("types") or ())
    if not types:
        return None
    scope = str(predicate.get("scope") or "element")
    pos = predicate.get("position")
    if scope in ("dict_key", "dict_value"):
        if not isinstance(value, dict):
            return None
        values = list(value.keys() if scope == "dict_key" else value.values())
    elif not isinstance(value, (list, tuple, set)):
        return True
    else:
        items = list(value)
        if scope == "element":
            values = items
        elif scope == "pair_endpoint":
            values = []
            for item in items:
                if not isinstance(item, (list, tuple)):
                    return False
                if pos is not None:
                    idx = int(pos)
                    if len(item) <= idx:
                        return False
                    values.append(item[idx])
                else:
                    values.extend(item)
        elif scope == "row_element":
            values = []
            for row in items:
                if not isinstance(row, (list, tuple)):
                    return False
                values.extend(row)
        elif scope == "row":
            values = items
        else:
            return None
    decisions = [_type_matches_any(v, types) for v in values]
    if any(d is False for d in decisions):
        return False
    return None if any(d is None for d in decisions) else True


def _eval_container_arity(predicate: Predicate, value: object) -> bool | None:
    arity = int(predicate.get("arity") or 0)
    if arity <= 0:
        return None
    if not isinstance(value, (list, tuple, set)):
        return True
    return all(isinstance(i, (list, tuple)) and len(i) == arity
               for i in value)


def evaluate_predicates(predicates: object, value: object) -> bool | None:
    overall: bool | None = True
    for predicate in predicates or ():
        result = evaluate_predicate(predicate, value)
        if result is False:
            return False
        if result is None:
            overall = None
    return overall


def evaluate_value(predicates: object, value: object) -> dict:
    results = []
    overall: bool | None = True
    for predicate in predicates or ():
        result = evaluate_predicate(predicate, value)
        results.append({"predicate": predicate.to_dict(),
                        "rendered": render_predicate_result(predicate, result),
                        "result": result})
        if result is False:
            overall = False
        elif result is None and overall is True:
            overall = None
    if not results:
        overall = None
    return {"ok": overall, "results": results}


def render_predicate_result(predicate: Predicate, result: bool | None) -> str:
    return f"{predicate.render()}={result}"


def render_predicate_evidence(predicate_results: list[dict]) -> str:
    return "; ".join(str(item.get("rendered") or "")
                     for item in predicate_results or [])


def render_value(value: object) -> str:
    return _render_value(value)


def stable_diagnostic_key(rule: str, test: str, call: str, row: object) -> str:
    return f"{rule}|{test}|{call}|{repr(_json_safe(row))}"


# ---------------------------------------------------------------------------
# Descriptor extraction
# ---------------------------------------------------------------------------

def _normalize_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _descriptor_segments(text: str) -> list[str]:
    parts = re.split(r"[;\n]+|(?<=[a-z0-9)])\.\s+(?=[A-Z])", text)
    return [p.strip() for p in parts if p.strip()]


def _acceptance_text(text: str) -> str:
    kept: list[str] = []
    for seg in _descriptor_segments(text):
        low = seg.lower()
        if re.search(r"\b(?:otherwise|else|raises?|reject(?:s|ed)?|invalid)\b",
                     low) and not re.search(
                r"\b(?:must|only|accepts?|expects?|requires?|non-empty)\b", low):
            break
        kept.append(re.sub(
            r"\b(?:otherwise|else|raises?|reject(?:s|ed)?)\b.*$", "", seg,
            flags=re.I).strip())
    return "; ".join(p for p in kept if p)


def _allows_none(text: str) -> bool:
    raw = str(text or "")
    if re.search(r"\b(?:nullable|null)\b|\bnone\s+or\b|\bor\s+none\b|"
                 r"\bmay\s+be\s+none\b", raw, re.I):
        return True
    for match in re.finditer(r"\boptional\b", raw, re.I):
        tail = raw[match.end():match.end() + 40].strip().lower()
        if not re.match(r"(?:leading|trailing|prefix|suffix)\b|['\"`.]", tail):
            return True
    return False


def _primary_type_info(text: str) -> tuple[tuple[str, ...], bool]:
    target = text
    for seg in _descriptor_segments(text):
        if _TYPE_WORD_RE.search(seg):
            target = seg
            break
    allow_none = _allows_none(text)
    types: list[str] = []
    for match in _TYPE_WORD_RE.finditer(target):
        tok = match.group(1).lower()
        typ = cm.TYPE_ALIAS.get(tok, cm.TYPE_ALIAS.get(tok.rstrip("s"), ""))
        if not typ:
            continue
        if typ == "none":
            allow_none = True
            continue
        if not types:
            types.append(typ)
            tail = target[match.end():]
            if typ in ("int", "float", "bool", "str"):
                alt = re.match(r"\s+or\s+(?:(?:an?|the)\s+)?"
                               r"(int|integer|float|bool|boolean|str|string)\b",
                               tail, re.I)
                if alt:
                    atok = alt.group(1).lower()
                    atyp = cm.TYPE_ALIAS.get(atok,
                                             cm.TYPE_ALIAS.get(atok.rstrip("s"), ""))
                    if atyp and atyp not in types:
                        types.append(atyp)
            elif typ in ("list", "tuple"):
                alt = re.match(r"\s+or\s+(list|tuple)s?\b", tail, re.I)
                if alt:
                    atyp = "list" if alt.group(1).lower().startswith("list") \
                        else "tuple"
                    if atyp not in types:
                        types.append(atyp)
        break
    return tuple(types), allow_none


def _scoped_numeric_text(text: str) -> str:
    segments = _descriptor_segments(text)
    ptype = cm.primary_type(text)
    idx = next((i for i, s in enumerate(segments)
                if ptype and cm.primary_type(s) == ptype), None)
    if idx is None:
        return _acceptance_text(text)
    return "; ".join(segments[:idx + 1] + [
        s for s in segments[idx + 1:] if cm.primary_type(s) == ptype])


def _numeric_predicates(text: str, clause: str, param: str) -> list[Predicate]:
    scoped = _scoped_numeric_text(text)
    out: list[Predicate] = []
    seen: set[tuple] = set()

    def add(kind: str, **kw: object) -> None:
        key = (kind, tuple(sorted(kw.items())))
        if key not in seen:
            seen.add(key)
            out.append(make_predicate(kind, clause=clause, param=param, **kw))
    for op, bound in cm.numeric_bounds(scoped):
        if op in (">=", ">"):
            add("numeric_min", bound=float(bound), inclusive=(op == ">="))
        elif op in ("<=", "<"):
            add("numeric_max", bound=float(bound), inclusive=(op == "<="))
    low = scoped.lower()
    if re.search(r"\bnon[-\s]?negative\b", low):
        add("numeric_min", bound=0.0, inclusive=True)
    if re.search(r"\bnon[-\s]?positive\b", low):
        add("numeric_max", bound=0.0, inclusive=True)
    if re.search(r"\bintegral\b|\binteger[-\s]valued\b|\bwhole\s+number\b",
                 low) or cm.primary_type(text) == "int":
        add("numeric_integral")
    return out


def _length_predicates(text: str, clause: str, param: str) -> list[Predicate]:
    out: list[Predicate] = []
    seen: set[tuple] = set()

    def add(kind: str, value: int) -> None:
        if value < 0 or (kind, value) in seen:
            return
        seen.add((kind, value))
        out.append(make_predicate(kind, clause=clause, param=param,
                                  value=int(value)))
    raw = _acceptance_text(text)
    bounds = cm.length_constraints(raw)
    if bounds.get("exact") is not None:
        add("length_exact", int(bounds["exact"]))
    if bounds.get("max") is not None:
        add("length_max", int(bounds["max"]))
    pattern = (r"\b(?:at\s+least|minimum(?:\s+of)?|no\s+(?:fewer|less)\s+"
               r"than)\s+(\d+|[a-z]+)\b[^.;,]{0,24}?\b(?:characters?|chars?|"
               r"digits?|letters?)\b|\b(\d+|[a-z]+)\s+or\s+more\s+"
               r"(?:characters?|chars?|digits?|letters?)\b")
    for match in re.finditer(pattern, raw, re.I):
        token = match.group(1) or match.group(2)
        if token and (token.isdigit() or token.lower() in cm.NUM_WORDS):
            add("length_min", cm.parse_number(token))
    return out


def _string_predicates(raw: str, clause: str, param: str,
                       has_grammar: bool) -> list[Predicate]:
    flags = cm.charset_flags(raw)
    low = raw.lower()
    out: list[Predicate] = []
    structural = bool(re.search(
        r"\b(?:optional|prefix|suffix|separator|separated|delimited|"
        r"delimiter|fraction(?:al)?|decimal|component|components|format|"
        r"form|grammar|pattern|template|regex)\b", low))
    digits_phr = re.search(
        r"\b(?:string|str|value|text|code|identifier)?\s*(?:of\s+|"
        r"consisting\s+of\s+|composed\s+of\s+|only\s+)?(?:ascii\s+)?"
        r"digits(?:\s*0-9)?\b", low) is not None
    if not has_grammar and not structural and (
            cm.all_digits_only(raw) or flags.get("ascii_digits_rule")
            or digits_phr):
        out.append(make_predicate("charset", clause=clause, param=param,
                                  charset="ascii_digits"))
    if not has_grammar and not structural:
        if flags.get("alnum_only") or (
                re.search(r"\b(?:ascii\s+)?(?:letters?\s+and\s+digits?|"
                          r"alphanumeric)\b", low)
                and re.search(r"\b(?:only|contains?|composed|consists?)\b",
                              low)):
            out.append(make_predicate("charset", clause=clause, param=param,
                                      charset="ascii_alnum"))
        elif re.search(r"\b(?:ascii\s+)?letters?\s+only\b|"
                       r"\bstring\s+of\s+(?:ascii\s+)?letters?\b", low):
            out.append(make_predicate("charset", clause=clause, param=param,
                                      charset="ascii_letters"))
    if (flags.get("nonempty_required") or flags.get("empty_rejected")) \
            and not flags.get("empty_allowed"):
        out.append(make_predicate("non_empty", clause=clause, param=param))
    if flags.get("whitespace_rejected"):
        out.append(make_predicate("no_whitespace", clause=clause, param=param))
    if flags.get("leading_zero_disallowed"):
        out.append(make_predicate("no_leading_zero", clause=clause,
                                  param=param))
    if re.search(r"\b(?:non[-\s]?blank|not\s+blank)\b", low):
        out.append(make_predicate("not_blank", clause=clause, param=param))
    return out


def _unique_types(tokens: object) -> list[str]:
    out: list[str] = []
    for token in tokens or []:
        low = str(token).lower()
        typ = cm.TYPE_ALIAS.get(low, cm.TYPE_ALIAS.get(low.rstrip("s"), ""))
        if typ and typ not in out:
            out.append(typ)
    return out


def _container_elements(text: str, schema: dict) -> list[Predicate]:
    out: list[Predicate] = []
    seen: set[tuple] = set()

    def add(scope: str, types: tuple, pos: int | None = None) -> None:
        if not types or (scope, tuple(types), pos) in seen:
            return
        seen.add((scope, tuple(types), pos))
        kw: dict = {"types": tuple(types), "scope": scope}
        if pos is not None:
            kw["position"] = int(pos)
        out.append(make_predicate("container_element", **kw))
    low = text.lower()
    if cm.primary_type(text) == "dict":
        m = re.search(r"\b(?:mapping|maps?)\s+(?:from\s+)?([a-z]+)\s+"
                      r"(?:keys?\s+)?(?:to|and)\s+([a-z]+)\b", low) or re.search(
                          r"\b([a-z]+)\s+keys?\s+(?:to|and)\s+([a-z]+)\b", low)
        if m:
            for cls, grp in (("dict_key", 1), ("dict_value", 2)):
                typ = cm.TYPE_ALIAS.get(m.group(grp), "")
                if typ:
                    add(cls, (typ,))
        return out
    pair = bool(schema.get("pair"))
    names = schema.get("pair_names")
    if pair and names:
        for idx, name in enumerate(names):
            m = re.search(
                rf"\b{re.escape(str(name))}\b\s*(?:is|are|:)\s*"
                r"(?:an?\s+)?(list|tuple|dict|str|string|int|integer|float|"
                r"bool|boolean)\b", text, re.I)
            if m and (typ := cm.TYPE_ALIAS.get(m.group(1).lower(), "")):
                add("pair_endpoint", (typ,), idx)
    if pair:
        m = re.search(r"\bwith\s+(?:an?\s+)?([a-z]+)(?:\s*\([^)]*\))?\s+"
                      r"(?:keys?|first)\s+and\s+([a-z]+)(?:\s*\([^)]*\))?\s+"
                      r"(?:values?|second)\b", text, re.I)
        if m:
            for pos, grp in ((0, 1), (1, 2)):
                typ = cm.TYPE_ALIAS.get(m.group(grp).lower(), "")
                if typ:
                    add("pair_endpoint", (typ,), pos)
        words = r"list|tuple|dict|str|string|int|integer|float|bool|boolean"
        for pat, scope_mode in (
                (rf"\b(?:with|of)\s+(?:an?\s+)?({words}(?:\s+or\s+{words})?)"
                 r"\s*(?:\([^)]*\))?\s*(?:endpoints?|elements?|values?|"
                 r"entries?|items?)\b", "pair_endpoint"),
                (r"\bpairs?\s+of\s+(?:known\s+)?(?:\w+\s+){0,3}?"
                 r"(str|string|int|integer|float|bool|list|tuple|dict|set)\b",
                 "pair_endpoint")):
            m = re.search(pat, text, re.I)
            if m:
                add(scope_mode, tuple(_unique_types(
                    re.findall(words, m.group(1), re.I) if scope_mode ==
                    "pair_endpoint" and "pairs?" not in pat else
                    [m.group(1)])))
        if schema.get("pair_element_types"):
            add("pair_endpoint", tuple(schema["pair_element_types"]))
        m = re.search(r"\b(?:each\s+)?(?:pair|item|element|entry|row)\s+is\s+"
                      r"(?:an?\s+)?(list|tuple)(?:\s+or\s+(list|tuple))?\b",
                      text, re.I)
        if m:
            add("element", tuple(_unique_types(
                [g for g in (m.group(1), m.group(2)) if g])))
    else:
        m = re.search(
            rf"\b(?:list|tuple|sequence|set)s?\s+of\s+(?:an?\s+)?(?:only\s+)?"
            rf"(?:(non[- ]?empty)\s+)?((?:{_TYPE_WORDS})(?:\s+or\s+"
            rf"(?:{_TYPE_WORDS}))?)\b", text, re.I) or re.search(
                rf"\b(?:of|containing|with)\s+(?:an?\s+)?"
                rf"((?:{_TYPE_WORDS})(?:\s+or\s+(?:{_TYPE_WORDS}))?)\s+"
                r"(?:items?|elements?|values?|tokens?|entries?|strings?)\b",
                text, re.I)
        if m:
            group = m.group(m.lastindex) if m.lastindex else ""
            add("element", tuple(_unique_types(
                re.findall(_TYPE_WORDS, group, re.I))))
        if re.search(r"\blists?\s+of\s+(?:non-empty\s+)?(?:lists?|tuples?)\b",
                     text, re.I):
            add("row", ("list", "tuple"))
    if schema.get("rows") and schema.get("row_types"):
        row_types = _unique_types(schema.get("row_types") or [])
        if schema.get("allow_row_tuple"):
            for extra in ("list", "tuple"):
                if extra not in row_types and (
                        extra == "tuple" or not row_types):
                    row_types.append(extra)
        add("row", tuple(row_types))
    return out


def _container_predicates(raw: str, ptype: str, clause: str,
                          param: str, schema: dict | None = None
                          ) -> tuple[list[Predicate], list[str]]:
    schema = schema if isinstance(schema, dict) else cm.container_schema(raw)
    out: list[Predicate] = []
    unmodeled: list[str] = []
    outer_types: list[str] = []
    outer = schema.get("outer") or ptype
    if outer in ("list", "tuple", "set", "dict"):
        outer_types.append(outer)
    if schema.get("accept_tuple") and "tuple" not in outer_types:
        outer_types.append("tuple")
    if ptype in ("list", "tuple") and ptype not in outer_types:
        outer_types.append(ptype)
    if schema.get("outer") == "tuple" and schema.get("accept_tuple") \
            and "list" not in outer_types:
        outer_types.append("list")
    if outer_types:
        out.append(make_predicate("container_outer", clause=clause,
                                  param=param, types=tuple(outer_types)))
    if schema.get("pair"):
        out.append(make_predicate("container_arity", clause=clause, param=param,
                                  arity=2, scope="pair"))
    out.extend(_container_elements(raw, schema))
    if schema.get("nonempty"):
        out.append(make_predicate("non_empty", clause=clause, param=param))
    rel = schema.get("pair_relation")
    if rel:
        unmodeled.append(f"pair ordering relation {rel[0]!r} {rel[2]} "
                         f"{rel[1]!r}")
    for key, label in (("unique", "unique/distinct elements"),
                       ("equal_length", "equal-length rows"),
                       ("nonempty_rows", "non-empty rows")):
        if schema.get(key):
            unmodeled.append(label)
    if schema.get("rows") and not schema.get("row_types"):
        unmodeled.append("row structure without explicit row container types")
    if schema.get("rows") and schema.get("row_types") and re.search(
            r"\bof\s+(?:ints?|strs?|strings?|floats?|bools?|lists?|tuples?)\b",
            raw, re.I) and not any(p.get("scope") == "row_element" for p in out):
        unmodeled.append("nested row element types")
    return out, unmodeled


def _unmodeled_reasons(raw: str, acceptance: str, ptype: str,
                       grammar_unparsed: bool, covered_extra: object,
                       has_grammar: bool) -> list[str]:
    reasons: list[str] = []
    if grammar_unparsed:
        reasons.append("unparsed fixed-format/grammar phrase")
    residual = cw.residual_tokens(
        acceptance, extra_covered=covered_extra,
        allow_format_class=has_grammar,
        allow_format_words=has_grammar)
    if residual:
        reasons.append("unmodeled descriptor wording: "
                       + ", ".join(residual[:6]))
    if _RELATION_CUE_RE.search(acceptance) and ptype not in ("int", "float"):
        reasons.append("unmodeled ordering/relation wording in descriptor")
    return reasons


@dataclass(frozen=True)
class ParamDomain:
    param: str
    predicates: tuple[Predicate, ...] = ()
    modeled: bool = False
    unmodeled: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"param": self.param,
                "predicates": [p.to_dict() for p in self.predicates],
                "modeled": self.modeled,
                "unmodeled": list(self.unmodeled),
                "sources": list(self.sources)}


@dataclass(frozen=True)
class RejectionClause:
    text: str
    exception_names: tuple[str, ...] = ()
    predicates: tuple[Predicate, ...] = ()
    unparsed: bool = False
    residual: tuple[str, ...] = ()
    source: str = ""

    def to_dict(self) -> dict:
        return {"text": self.text,
                "exception_names": list(self.exception_names),
                "predicates": [p.to_dict() for p in self.predicates],
                "unparsed": self.unparsed,
                "residual": list(self.residual),
                "source": self.source}


@dataclass(frozen=True)
class ValidationDomain:
    symbol: str
    exception_names: tuple[str, ...] = ()
    params: tuple[tuple[str, ParamDomain], ...] = ()
    shared_predicates: tuple[Predicate, ...] = ()
    rejection_clauses: tuple[RejectionClause, ...] = ()
    unparsed: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    def param(self, name: str) -> ParamDomain | None:
        for key, value in self.params:
            if key == name:
                return value
        return None

    def predicates_for(self, param: str) -> tuple[Predicate, ...]:
        pd = self.param(param)
        out: list[Predicate] = []
        for pred in tuple(pd.predicates if pd else ()) + tuple(
                self.shared_predicates):
            if pred not in out:
                out.append(pred)
        return tuple(out)

    def to_dict(self) -> dict:
        return {"symbol": self.symbol,
                "exception_names": list(self.exception_names),
                "params": {k: v.to_dict() for k, v in self.params},
                "shared_predicates": [p.to_dict()
                                      for p in self.shared_predicates],
                "rejection_clauses": [c.to_dict()
                                      for c in self.rejection_clauses],
                "unparsed": list(self.unparsed),
                "sources": list(self.sources)}


def _is_substantive(pred: Predicate) -> bool:
    if pred.kind == "type":
        return bool(pred.get("allow_none")) or len(
            tuple(pred.get("types") or ())) > 1
    if pred.kind in ("numeric_integral", "container_outer"):
        return pred.kind == "container_outer" and len(
            tuple(pred.get("types") or ())) > 1
    return True


def descriptor_text(descriptor: object) -> str:
    """Return prose for a string or structured public parameter descriptor."""
    if isinstance(descriptor, dict):
        parts: list[str] = []
        for key in ("description", "desc", "text"):
            value = descriptor.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value)
        type_value = descriptor.get("type")
        if isinstance(type_value, str) and type_value.strip():
            if not parts or not _primary_type_info(" ".join(parts))[0]:
                parts.append(type_value)
        return " ".join(parts)
    return str(descriptor or "")


def descriptor_format_spec(descriptor: object) -> object:
    if not isinstance(descriptor, dict):
        return None
    keys = ("regex", "pattern", "format", "grammar", "template")
    if any(descriptor.get(key) for key in keys):
        return {key: descriptor.get(key) for key in keys
                if descriptor.get(key)}
    return None


def extract_param_domain(param: str, descriptor: object,
                         clause_override: str = "",
                         format_spec: object = None) -> ParamDomain:
    raw = _normalize_text(descriptor_text(descriptor))
    clause = clause_override or raw[:MAX_CLAUSE_CHARS]
    if not raw:
        return ParamDomain(param=str(param), modeled=False,
                           unmodeled=("empty descriptor",), sources=(clause,))
    spec = format_spec if format_spec is not None \
        else descriptor_format_spec(descriptor)
    structured_supplied = spec is not None
    structured_rx = fg.parse_structured_format(spec)
    types, allow_none = _primary_type_info(raw)
    acceptance = _acceptance_text(raw)
    ptype = types[0] if types else ""
    preds: list[Predicate] = []
    unmodeled: list[str] = []
    if structured_supplied:
        grammar_rx = structured_rx
    else:
        grammar_rx = fg.parse_grammar_from_text(acceptance)
    has_grammar = grammar_rx is not None
    grammar_cue = bool(_GRAMMAR_CUE_RE.search(acceptance))
    if structured_supplied and not structured_rx:
        unmodeled.append("unparseable structured format specification")
    if has_grammar:
        preds.append(make_predicate(
            "fixed_format", clause=clause, param=param,
            pattern=grammar_rx, bounded=fg.pattern_is_bounded(grammar_rx)))
    schema: dict = {}
    if not types:
        unmodeled.append("no recognized type token in descriptor")
    elif all(t in ("list", "tuple", "set", "dict") for t in types) and ptype \
            in ("list", "tuple", "set", "dict"):
        schema = cm.container_schema(raw)
        cp, cu = _container_predicates(raw, ptype, clause, param, schema)
        preds.extend(cp)
        unmodeled.extend(cu)
    else:
        preds.append(make_predicate("type", clause=clause, param=param,
                                    types=tuple(types), allow_none=allow_none))
        if any(t in ("int", "float") for t in types):
            preds.extend(_numeric_predicates(raw, clause, param))
        if "str" in types or ptype == "str":
            if _NOT_BOOL_RE.search(raw):
                preds.append(make_predicate("not_bool", clause=clause,
                                           param=param))
            preds.extend(_length_predicates(raw, clause, param))
            preds.extend(_string_predicates(raw, clause, param, has_grammar))
            if has_grammar:
                preds = [p for p in preds if p.kind != "charset"]
        elif _NOT_BOOL_RE.search(raw):
            preds.append(make_predicate("not_bool", clause=clause, param=param))
    container_type = ptype in ("list", "tuple", "set", "dict")
    container_nonempty = bool(re.search(
        r"\bnon[-\s]?empty\s+(?:list|tuple|set|dict|container|collection|"
        r"sequence)\b|\b(?:list|tuple|set|dict|container|collection|"
        r"sequence)s?\s+(?:must\s+(?:be\s+)?(?:non-empty|not\s+be\s+empty)|"
        r"(?:is|are)\s+non-empty)\b", acceptance, re.I))
    if not has_grammar and re.search(r"\bnon[-\s]?empty\b", acceptance, re.I) \
            and not any(p.kind == "non_empty" for p in preds) \
            and not cm.charset_flags(raw).get("empty_allowed") \
            and (not container_type or container_nonempty):
        preds.append(make_predicate("non_empty", clause=clause, param=param))
    covered_extra = {str(param).lower()} if param else set()
    for pair_name in (schema.get("pair_names") or ()):
        if pair_name:
            covered_extra.add(str(pair_name).lower())
    unmodeled.extend(_unmodeled_reasons(
        raw, acceptance, ptype,
        grammar_cue and not has_grammar and not structured_rx,
        covered_extra, has_grammar))
    deduped: list[Predicate] = []
    for pred in preds:
        if pred not in deduped:
            deduped.append(pred)
    return ParamDomain(param=str(param), predicates=tuple(deduped),
                       modeled=False,
                       unmodeled=tuple(dict.fromkeys(unmodeled)),
                       sources=(clause,))


def _parse_number_token(token: str) -> int | None:
    return fg.parse_number_token(token)


def _parse_class_token(text: str) -> str | None:
    return fg.class_token_to_regex(text)


def _parse_grammar_from_text(text: str) -> str | None:
    return fg.parse_grammar_from_text(text)


# ---------------------------------------------------------------------------
# Invariant clause mapping and rendering
# ---------------------------------------------------------------------------

def _statement_clauses(text: str) -> list[str]:
    raw = _normalize_text(text)
    if not raw:
        return []
    out: list[str] = []
    for part in re.split(r";\s*|\.\s+(?=[A-Z])", raw):
        part = part.strip(" .")
        if len(part) >= 4 and part not in out:
            out.append(part[:MAX_CLAUSE_CHARS])
    return out


def _invariant_list(invariants: object) -> list[dict]:
    if isinstance(invariants, dict):
        return [invariants]
    if isinstance(invariants, (list, tuple)):
        return [x for x in invariants if isinstance(x, dict)]
    return []


def invariant_clauses_for_entry(entry: dict, invariants: object) -> list[str]:
    if not isinstance(entry, dict):
        return []
    symbol = str(entry.get("symbol") or "").strip()
    module = str(entry.get("module") or "").strip()
    out: list[str] = []
    for inv in _invariant_list(invariants):
        target = str(inv.get("target") or "").strip()
        covers = inv.get("covers")
        cover_list = ([str(x) for x in covers]
                      if isinstance(covers, (list, tuple, set)) else [])
        matched = False
        if cover_list and symbol and symbol in cover_list:
            matched = True
        elif target and symbol:
            if re.split(r"[:.]", target)[-1] == symbol or target.endswith(
                    "." + symbol) or target.endswith(":" + symbol) \
                    or (module and target == module):
                matched = True
        elif not target and not cover_list and symbol:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}"
                         r"(?![A-Za-z0-9_])", str(inv.get("statement") or "")):
                matched = True
        if matched:
            out.extend(_statement_clauses(str(inv.get("statement") or "")))
    return out


def extract_validation_domain(entry: dict,
                              invariants: object = None) -> ValidationDomain:
    """Build a conservative typed validation domain for one contract export."""
    from . import validation_grounding as _vg
    return _vg.extract_validation_domain(entry, invariants)


def extract_validation_domains(contract: object,
                               invariants: object = None
                               ) -> dict[str, ValidationDomain]:
    from . import validation_grounding as _vg
    return _vg.extract_validation_domains(contract, invariants)


def parse_rejection_clause(text: str, param_names: list[str], context: dict,
                           exception_names: tuple[str, ...] = (),
                           source: str = "") -> RejectionClause:
    from . import validation_grounding as _vg
    return _vg.parse_rejection_clause(text, param_names, context,
                                      exception_names, source)


def render_clause_evidence(domain: ValidationDomain, max_items: int = 4) -> str:
    parts: list[str] = []
    if domain.exception_names:
        parts.append("exceptions=" + ",".join(domain.exception_names))
    for rc in domain.rejection_clauses[:max_items]:
        label = "clause" if not rc.unparsed else "unparsed-clause"
        names = ("[" + ",".join(rc.exception_names) + "]"
                 if rc.exception_names else "")
        parts.append(f"{label}{names}: {rc.text}")
    if domain.unparsed:
        parts.append("unparsed: " + "; ".join(domain.unparsed[:2]))
    return " | ".join(parts) if parts else "no documented rejection clause"


def render_domain_evidence(domain: ValidationDomain, bound: dict,
                           max_predicates: int = 8) -> str:
    chunks: list[str] = []
    lines: list[str] = []
    for param, (value, ok) in bound.items():
        if not ok:
            lines.append(f"{param}=<dynamic>")
            continue
        lines.append(f"{param}={_render_value(value)}")
        preds = domain.predicates_for(param)
        if preds:
            detail = evaluate_value(preds, value)
            rendered = [str(x.get("rendered"))
                        for x in detail.get("results") or []][:max_predicates]
            chunks.append(f"{param}: " + ", ".join(rendered))
        else:
            chunks.append(f"{param}: <no modeled predicates>")
    return (f"row({', '.join(lines)}); predicates["
            f"{'; '.join(chunks)}]; {render_clause_evidence(domain)}")
