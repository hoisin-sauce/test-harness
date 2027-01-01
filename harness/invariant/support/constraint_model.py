"""Generic public contract/parameter constraint parsing.

This module turns public parameter descriptions and invariant clauses into
small, typed constraint dictionaries used by case-obligation derivation,
case-coverage validation, and deterministic semantic checks.  It is phrase
based only as a conservative fallback; unsupported/ambiguous text yields no
constraint rather than an invented requirement.
"""
from __future__ import annotations

import ast
import re

TYPE_ALIAS = {
    "list": "list", "lists": "list", "tuple": "tuple", "tuples": "tuple",
    "dict": "dict", "dicts": "dict", "set": "set", "sets": "set",
    "str": "str", "strs": "str", "string": "str", "strings": "str",
    "int": "int", "ints": "int", "integer": "int", "integers": "int",
    "float": "float", "floats": "float", "bool": "bool",
    "bools": "bool", "boolean": "bool", "booleans": "bool",
    "none": "none", "null": "none",
}
_TYPE_TOKEN_RE = re.compile(
    r"\b(lists?|tuples?|dicts?|sets?|strs?|strings?|ints?|integers?|\bfloats?|"
    r"\bbools?|booleans?|none|null)\b", re.I)
NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30,
}
_BOUND_RE = re.compile(r"(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)")
_BETWEEN_RE = re.compile(
    r"\bbetween\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)\b", re.I)
_RANGE_WORD_RE = re.compile(
    r"\b(?:from|in)?\s*(-?\d+(?:\.\d+)?)\s*(?:\.\.|to)\s*"
    r"(-?\d+(?:\.\d+)?)\b", re.I)
_AT_LEAST_RE = re.compile(
    r"\b(?:at\s+least|no\s+less\s+than|minimum(?:\s+of)?)\s+"
    r"(-?\d+(?:\.\d+)?)\b", re.I)
_AT_MOST_RE = re.compile(
    r"\b(?:at\s+most|no\s+more\s+than|maximum(?:\s+of)?|up\s+to)\s+"
    r"(-?\d+(?:\.\d+)?)\b", re.I)
_POSITIVE_RE = re.compile(r"\b(?:positive|strictly\s+positive)\b", re.I)


def _text(value: object) -> str:
    return str(value or "").strip()


def primary_type(text: object) -> str:
    match = _TYPE_TOKEN_RE.search(_text(text))
    if not match:
        return ""
    token = match.group(1).lower()
    return TYPE_ALIAS.get(token, TYPE_ALIAS.get(token.rstrip("s"), ""))


def parse_number(token: str) -> int:
    low = str(token).strip().lower()
    if low.isdigit():
        return int(low)
    return NUM_WORDS.get(low, 0)


def is_callable_description(desc: object) -> bool:
    text = _text(desc)
    if re.search(
            r"\b(?:callable|function\s+object|callback\s+function|"
            r"predicate\s+function|callable\s+object)\b", text, re.I):
        return True
    if re.search(r"\b(?:callback|callable|function|lambdas?)\b",
                 text, re.I):
        # Avoid classifying names/URLs that merely mention a function.
        if not re.search(
                r"\b(?:name|url|uri|path|identifier|label|message)\b",
                text, re.I):
            return True
    return False


def numeric_bounds(text: object) -> list[tuple[str, float]]:
    raw = _text(text)
    out: list[tuple[str, float]] = []
    for op, num in _BOUND_RE.findall(raw):
        out.append((op, float(num)))
    for num in _AT_LEAST_RE.findall(raw):
        out.append((">=", float(num)))
    for num in _AT_MOST_RE.findall(raw):
        out.append(("<=", float(num)))
    between = _BETWEEN_RE.search(raw)
    if between:
        lo, hi = float(between.group(1)), float(between.group(2))
        if lo <= hi:
            out.extend([(">=", lo), ("<=", hi)])
    for match in _RANGE_WORD_RE.finditer(raw):
        lo, hi = float(match.group(1)), float(match.group(2))
        if lo <= hi:
            out.extend([(">=", lo), ("<=", hi)])
    if _POSITIVE_RE.search(raw) and not any(op in (">", ">=")
                                           for op, _ in out):
        out.append((">", 0.0))
    return out


def length_constraints(text: object) -> dict:
    raw = _text(text)
    out: dict = {}
    exact = re.search(
        r"\b(?:exactly|exact\s+length\s+(?:of\s+)?)"
        r"\s*(\d+|[a-z]+)(?:\s+|-)(?:characters?|chars?)\b", raw, re.I)
    if exact:
        n = parse_number(exact.group(1))
        if n:
            out["exact"] = n
    if "exact" not in out:
        m = re.search(r"\bexact(?:ly)?\s+length\s+(?:of\s+)?(\d+|[a-z]+)\b",
                      raw, re.I)
        if m:
            n = parse_number(m.group(1))
            if n:
                out["exact"] = n
        m2 = re.search(r"\b(\d+|[a-z]+)-character\b", raw, re.I)
        if not m and m2:
            n = parse_number(m2.group(1))
            if n:
                out["exact"] = n
    atmost = re.search(
        r"\b(?:at\s+most|no\s+more\s+than|maximum(?:\s+of)?|up\s+to|"
        r"max(?:imum)?\s+length(?:\s+of)?)\s*(\d+|[a-z]+)"
        r"(?:\s+)?(?:characters?|chars?)?\b", raw, re.I)
    if atmost and "exact" not in out:
        n = parse_number(atmost.group(1))
        if n:
            out["max"] = n
    return out


def charset_flags(text: object) -> dict:
    raw = _text(text)
    low = raw.lower()
    # Split on clause boundaries so a rejection phrase in one clause does not
    # attach to an unrelated charset mention elsewhere in the same prose.
    clauses = [c.strip() for c in re.split(r"[.;\n]+", raw) if c.strip()]
    ascii_digit_rule = False
    camel_ascii_rule = False
    nonempty_required = False
    nonempty_rejected = False
    empty_allowed = False
    whitespace_rejected = False
    leading_zero_disallowed = False
    alnum_only = False
    for clause in clauses:
        cl = clause.lower()
        has_digits = re.search(
            r"\b(?:ascii\s+)?digits?\b|\b0-9\b", cl) is not None
        has_letters = re.search(
            r"\b(?:ascii\s+)?letters?\b|\ba-z\b", cl) is not None
        rejects = re.search(
            r"\b(?:otherwise|raises?|raising|reject(?:s|ed|ing)?|"
            r"invalid|forbidden|not\s+allowed|not\s+permitted)\b", cl) \
            is not None
        if has_digits and rejects:
            ascii_digit_rule = True
        if has_digits and re.search(
                r"\b(?:non-ascii|nonascii)\s+digits?\b", cl):
            camel_ascii_rule = True
        if re.search(r"\bnon-empty\b|\bnonempty\b", cl):
            nonempty_required = True
        if re.search(r"\bempty\b", cl) and re.search(
                r"\b(?:allowed|valid|ok|permitted)\b", cl):
            empty_allowed = True
        for sub in re.split(r",", cl):
            if re.search(r"\b(?:non-empty|nonempty)\b", sub) and re.search(
                    r"\b(?:otherwise|raises?|reject(?:s|ed)?|invalid|"
                    r"forbidden|not\s+allowed|not\s+permitted)\b", sub):
                nonempty_rejected = True
            if re.search(r"\bempty\b", sub) and re.search(
                    r"\b(?:raises?|reject(?:s|ed)?|invalid|forbidden|"
                    r"not\s+allowed|not\s+permitted)\b", sub):
                nonempty_rejected = True
        if re.search(r"\b(?:non-empty|nonempty)\b", cl) and re.search(
                r"\b(?:strings?|str|text|value|input|blank|lists?|tuples?|"
                r"sets?)\b", cl):
            nonempty_required = True
        reject_terms = (
            r"reject(?:s|ed|ing)?|raises?|raising|invalid|forbidden|"
            r"must\s+not|not\s+allowed|not\s+permitted|disallow(?:s|ed)?")
        if re.search(r"\bwhitespace\b[^.;]{0,60}\b(?:" + reject_terms + r")\b",
                     cl) or re.search(
                r"\b(?:" + reject_terms + r")\b[^.;]{0,60}\bwhitespace\b",
                cl):
            whitespace_rejected = True
        # "no leading/trailing whitespace" states a rejection explicitly.
        if re.search(
                r"\bno\s+(?:leading|trailing|surrounding)\s+whitespace\b|"
                r"\bno\s+whitespace\b", cl):
            whitespace_rejected = True
        if re.search(r"\bleading\s+zeros?\b", cl):
            if re.search(
                    r"\b(?:no\s+leading\s+zeros?|forbidden|invalid|reject|"
                    r"raises?|otherwise|not\s+allowed|not\s+permitted)\b",
                    cl):
                leading_zero_disallowed = True
        if re.search(
                r"\b(?:contain(?:s|ing)?\s+only|only\s+contain(?:s|ing)?|"
                r"composed\s+of\s+only|consists?\s+of\s+only|strictly)\s+"
                r"(?:ascii\s+)?(?:letters?\s+and\s+digits?|alpha\s*numeric)"
                r"|\bonly\s+(?:ascii\s+)?letters?\s+and\s+digits?"
                r"|\bascii\s+letters?\s+and\s+digits?\s*"
                r"\(\s*a-z\s*,\s*0-9\s*\)", cl):
            alnum_only = True
    if not ascii_digit_rule:
        # A rejection clause immediately following a digit-format clause
        # (for example "ASCII digits only; otherwise ValueError") establishes
        # the ASCII-digit rule.  Do not attach a distant unrelated rejection
        # (such as a non-str type check) to a digit-tokenization clause.
        for idx, clause in enumerate(clauses):
            if not re.search(r"\b(?:ascii\s+)?digits?\b|\b0-9\b",
                             clause, re.I):
                continue
            if idx + 1 >= len(clauses):
                continue
            nxt = clauses[idx + 1].strip().lower()
            if re.match(
                    r"^(?:otherwise|else|invalid|reject(?:s|ed)?|raises?|"
                    r"error|valueerror|typeerror)\b", nxt) and re.search(
                        r"\b(?:otherwise|invalid|reject(?:s|ed)?|raises?|"
                        r"error|valueerror|typeerror|forbidden|"
                        r"not\s+allowed)\b", nxt):
                ascii_digit_rule = True
                break
    return {
        "ascii_digits_rule": ascii_digit_rule or camel_ascii_rule,
        "nonempty_required": nonempty_required,
        "empty_allowed": empty_allowed or not nonempty_rejected
        and re.search(r"\bempty\b[^.;]{0,40}\b(?:allowed|valid|ok)\b",
                      low) is not None,
        "empty_rejected": nonempty_rejected,
        "whitespace_rejected": whitespace_rejected,
        "leading_zero_disallowed": leading_zero_disallowed,
        "leading_zero_scope": "",
        "alnum_only": alnum_only,
    }


def all_digits_only(text: object) -> bool:
    """True only when the descriptor states the whole value is ASCII digits."""
    raw = _text(text)
    # A descriptor mentioning normalization, affixes, or composite components
    # does not mean the raw argument must itself be all digits.
    if re.search(
            r"\b(?:trim\w*|strip\w*|whitespace|prefix\w*|suffix\w*|optional|"
            r"decimal|fraction\w*|part|component\w*|separator\w*|delimited|"
            r"replace\w*|remove\w*|transform\w*)\b",
            raw, re.I):
        return False
    clauses = [c.strip() for c in re.split(r"[.;]", raw) if c.strip()]
    digit_clause = None
    for clause in clauses:
        if re.search(
                r"\b(?:string|str|value|text|input)?\s*(?:of\s+)?(?:ascii\s+)?"
                r"digits?\b|\b0-9\b|\bdigits?\s+only\b|\bonly\s+digits?\b|"
                r"\bdigits?\s+0-9\b", clause, re.I):
            digit_clause = clause
            break
    if not digit_clause:
        return False
    low = digit_clause.lower()
    return bool(re.search(
        r"\b(?:only|all|composed\s+of|consists?\s+of|string\s+of|str\s+of|"
        r"every\s+character|characters?\s+(?:are|must\s+be))\b", low))


def container_schema(text: object) -> dict:
    raw = _text(text)
    low = raw.lower()
    accept_tuple = bool(re.search(
        r"\blists?\s+or\s+tuples?|\btuples?\s+or\s+lists?", raw, re.I))
    outer = primary_type(raw)
    if outer not in ("list", "tuple", "set", "dict"):
        # Infer container from phrase.
        if re.search(r"\blists?\s+or\s+tuples?|\btuples?\s+or\s+lists?", raw,
                     re.I):
            outer = "list"
        elif re.search(r"\blists?\b", raw, re.I):
            outer = "list"
        elif re.search(r"\btuples?\b", raw, re.I):
            outer = "tuple"
    pair_shape = re.search(
        r"\(([a-zA-Z_]\w*)\s*,\s*([a-zA-Z_]\w*)\)", raw)
    pair_relation = None
    if pair_shape:
        a, b = pair_shape.group(1), pair_shape.group(2)
        rel = re.search(
            rf"\b{re.escape(a)}\s*(<=|<|>=|>)\s*{re.escape(b)}\b", raw)
        if rel:
            pair_relation = (a, b, rel.group(1))
    pair = bool(re.search(r"\bpairs?\b|\btwo-element\b", raw, re.I))
    if not pair and pair_shape and re.search(
            r"\b(?:tuples?|pairs?|records?|entries?)\b", raw, re.I):
        pair = True
    nested_text = re.sub(r"\([^)]*\bnot\b[^)]*\)", " ", raw, flags=re.I)
    nested_text = re.sub(r"\b(?:not|never)\s+(?:a\s+)?(?:nested\s+)?"
                         r"lists?\b", " ", nested_text, flags=re.I)
    nested = bool(re.search(
        r"\blists?\s+of\s+(?:non-empty\s+|equal[- ]length\s+)*lists?\b|"
        r"\brows?\b|\bmatri(?:x|ces)\b|\bgrid\b", nested_text, re.I))
    equal_length = bool(re.search(
        r"\bequal[- ]length\b|\bsame[- ]length\b|\brectangular\b", raw,
        re.I))
    nonempty_rows = bool(re.search(
        r"\b(?:non-empty|nonempty)\s+(?:[a-z-]+\s+){0,3}"
        r"(?:lists?|rows?|tuples?)\b", raw, re.I))
    unique = bool(re.search(r"\bunique\b|\bdistinct\b", raw, re.I))
    # Structured row shape: inner row container type(s), when the outer
    # contract explicitly describes a matrix/row-of-container shape.
    row_types: list[str] = []
    if nested:
        row_clause = re.search(
            r"\b(?:list|tuple|sequence)s?\s+of\s+(.*)$", raw, re.I)
        row_text = row_clause.group(1) if row_clause else raw
        for match in re.finditer(
                r"\b(lists?|tuples?)\b", row_text, re.I):
            kind = "list" if match.group(1).lower().startswith("list") \
                else "tuple"
            if kind not in row_types:
                row_types.append(kind)
    allow_row_tuple = bool(
        "tuple" in row_types
        or re.search(r"\blists?\s+or\s+tuples?\b|\btuples?\s+or\s+lists?\b",
                     raw, re.I))
    if "list" in row_types and allow_row_tuple and "tuple" not in row_types:
        row_types.append("tuple")
    # Structured pair element types from generic wording such as
    # "pairs whose endpoints are strings" or "pairs with str keys and int
    # values".  Ambiguous union lists are left undecided.
    pair_element_types: list[str] = []
    elem_clause = re.search(
        r"(?:pairs?|tuples?|records?|entries?|elements?|items?|endpoints?|"
        r"members?|values?|fields?)\b([^.;]{0,100})", raw, re.I)
    if pair and elem_clause:
        type_tokens = _TYPE_TOKEN_RE.findall(elem_clause.group(1))
        seen_types: list[str] = []
        for token in type_tokens:
            typ = TYPE_ALIAS.get(token.lower(),
                                 TYPE_ALIAS.get(token.lower().rstrip("s"), ""))
            if typ and typ not in seen_types:
                seen_types.append(typ)
        if len(seen_types) == 1:
            pair_element_types = seen_types
    return {
        "outer": outer, "accept_tuple": accept_tuple,
        "pair": pair, "pair_names": (
            (pair_shape.group(1), pair_shape.group(2))
            if pair_shape else None),
        "pair_relation": pair_relation,
        "pair_element_types": pair_element_types,
        "rows": nested and bool(re.search(
            r"\blists?\s+of\b|\brows?\b|\bmatri(?:x|ces)\b|\bgrid\b",
            nested_text, re.I)),
        "row_types": row_types,
        "allow_row_tuple": allow_row_tuple,
        "equal_length": equal_length, "nonempty_rows": nonempty_rows,
        "unique": unique,
        "nonempty": bool(re.search(
            r"\bnon-empty\s+(?:lists?|tuples?|sets?)\b|\bnonempty\s+"
            r"(?:lists?|tuples?|sets?)\b", raw, re.I)),
        "elem_text": "",
    }


def describe_public_semantics(contract: object) -> dict:
    """Additive structured snapshot of public parameter/constraint semantics.

    Only explicit, parseable public contract fields are represented; unknown
    prose is omitted rather than guessed.
    """
    out: dict[str, dict] = {}
    if not isinstance(contract, dict):
        return out
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        symbol = f"{entry.get('module') or ''}:{entry.get('symbol') or ''}"
        params = entry.get("parameters")
        sem_params: dict[str, dict] = {}
        if isinstance(params, dict):
            for name, desc in params.items():
                raw = str(desc or "")
                info: dict = {
                    "type": primary_type(raw),
                    "callable": is_callable_description(raw),
                    "bounds": numeric_bounds(raw),
                    "length": length_constraints(raw),
                    "charset": charset_flags(raw),
                    "all_digits_only": all_digits_only(raw),
                    "container": container_schema(raw),
                }
                sem_params[str(name)] = info
        rules = entry.get("rules") if isinstance(entry.get("rules"), dict) else {}
        out[symbol] = {
            "kind": entry.get("kind"),
            "signature": entry.get("signature"),
            "parameters": sem_params,
            "raises": [
                parsed.get("names") for parsed in
                __import__("harness.design.contract_eval", fromlist=["x"])
                .parse_raises_list(entry.get("raises") or [])
            ],
            "formula": rules.get("formula") or entry.get("formula") or "",
            "examples": rules.get("examples") or entry.get("examples") or [],
        }
    return out


def filter_result(text: object) -> dict | None:
    """Parse simple structured result-shape phrases if present."""
    raw = _text(text)
    low = raw.lower()
    if re.search(r"\breturns?\s+(?:a\s+)?(?:value\s+)?none\b", low):
        if not re.search(
                r"\b(?:when|if|otherwise|unless|may|sometimes|conditional)\b",
                low):
            return {"returns_none": True}
    return None


def literal_value(default: object):
    try:
        return ast.literal_eval(str(default))
    except (ValueError, SyntaxError, TypeError):
        return None
