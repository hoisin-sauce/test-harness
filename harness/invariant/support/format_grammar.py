"""Generic closed-world format/grammar parsing for public contract prose.

Structured format/regex fields are preferred when supplied.  Natural-language
parsing recognizes only complete, fully consumed format clauses built from
character classes, quantifiers, literal separators/affixes, and generic
structural words; any leftover non-structural wording yields ``None``
(unmodeled/advisory) instead of a guessed whole-string pattern.
"""
from __future__ import annotations

import re

from . import constraint_model as cm

MAX_GRAMMAR_CHARS = 200
MAX_COMPONENTS = 32
_NUM_WORD = (r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|"
             r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
             r"seventeen|eighteen|nineteen|twenty|thirty)")
_SEP_WORDS = {
    "dot": ".", "dots": ".", "period": ".", "periods": ".",
    "hyphen": "-", "hyphens": "-", "dash": "-", "dashes": "-",
    "colon": ":", "colons": ":", "slash": "/", "slashes": "/",
    "underscore": "_", "underscores": "_", "comma": ",", "commas": ",",
    "pipe": "|", "pipes": "|", "space": " ", "spaces": " ",
}
_COMPONENT_NOUNS = frozenset({
    "component", "components", "part", "parts", "field", "fields",
    "segment", "segments", "group", "groups", "chunk", "chunks",
    "block", "blocks", "section", "sections", "slot", "slots",
    "piece", "pieces", "token", "tokens",
})
_SEP_VERBS = frozenset({"separated", "delimited", "joined", "divided"})
_PREFIX_WORDS = frozenset({
    "a", "an", "the", "string", "strings", "str", "strs", "text", "texts",
    "value", "values", "code", "codes", "input", "inputs", "identifier",
    "identifiers", "name", "names", "label", "labels", "format", "form",
    "grammar", "pattern", "template", "regex", "must", "should", "be", "is",
    "are", "of", "in", "with", "using", "as", "containing", "contains",
    "consisting", "consist", "composed", "only", "strictly",
})
_CONNECTOR_WORDS = frozenset({
    "followed", "by", "then", "plus", "and", "with", "preceded",
})
_PURE_AFFIX = frozenset({"optional", "leading", "trailing", "prefix",
                         "suffix", "starts", "starting", "ends", "ending"})
_LEX_RE = re.compile(
    r"'[^']*'|\"[^\"]*\"|`[^`]*`|[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def normalize_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def parse_number_token(token: object) -> int | None:
    low = str(token or "").strip().lower()
    if low.isdigit():
        return int(low)
    return int(cm.NUM_WORDS[low]) if low in cm.NUM_WORDS else None


def pattern_is_bounded(pattern: object) -> bool:
    return not bool(re.search(r"[*+?]|\{\d+,\}", str(pattern or "")))


def template_to_regex(content: str) -> str | None:
    if not content or len(content) > MAX_GRAMMAR_CHARS:
        return None
    allowed = {"[0-9]", "[a-z]", "[A-Z]", "[A-Za-z]", "[a-zA-Z]",
               "[A-Za-z0-9]", "[a-zA-Z0-9]", "[0-9A-Za-z]", "[0-9a-zA-Z]"}
    out: list[str] = []
    saw_class = False
    i = 0
    while i < len(content):
        if content.startswith("\\d", i):
            out.append("[0-9]")
            saw_class = True
            i += 2
            continue
        ch = content[i]
        if ch == "[":
            j = content.find("]", i + 1)
            inner = content[i:j + 1] if j >= 0 else ""
            if inner not in allowed:
                return None
            out.append(inner)
            saw_class = True
            i = j + 1
            continue
        if ch == "{":
            m = re.match(r"\{\d+(?:,\d*)?\}", content[i:])
            if not m:
                return None
            out.append(m.group(0))
            i += len(m.group(0))
            continue
        if ch in "+*?":
            out.append(ch)
        elif ch in "()|^$\\" or not (32 <= ord(ch) <= 126):
            return None
        else:
            out.append(re.escape(ch))
        i += 1
    if not saw_class:
        return None
    pattern = "".join(out)
    return pattern if _compiles(pattern) else None


def _compiles(pattern: str) -> bool:
    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


def _explicit_regex(value: object) -> str | None:
    s = normalize_text(value).strip("`")
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1].strip()
    if not s or len(s) > MAX_GRAMMAR_CHARS:
        return None
    if s.startswith("^"):
        s = s[1:]
    if s.endswith("$") and not s.endswith("\\$"):
        s = s[:-1]
    if not s or not _compiles(s):
        return None
    return s


def parse_structured_format(spec: object) -> str | None:
    """Parse explicit contract format/regex/grammar/template fields."""
    if spec is None:
        return None
    if isinstance(spec, str):
        return template_to_regex(spec) or _explicit_regex(spec)
    if isinstance(spec, dict):
        for key in ("regex", "pattern", "format", "grammar", "template"):
            value = spec.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            if key in ("regex", "pattern"):
                rx = _explicit_regex(value)
                if rx:
                    return rx
            rx = template_to_regex(value.strip()) or _explicit_regex(value)
            if rx:
                return rx
    return None


def _lex(text: str) -> list[str]:
    tokens = _LEX_RE.findall(str(text or "").lower())
    return [tok for tok in tokens if tok not in {"-", "'", '"', "`"}]


def _literal(tok: str) -> str | None:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"`":
        content = tok[1:-1]
        if 1 <= len(content) <= 4:
            return re.escape(content)
        return None
    if len(tok) == 1 and not tok.isalnum():
        return re.escape(tok)
    return None


def _class_at(tokens: list[str], start: int) -> tuple[str, int] | None:
    if start >= len(tokens):
        return None
    i = start
    modifiers: set[str] = set()
    while i < len(tokens):
        tok = tokens[i]
        if tok == "ascii":
            modifiers.add("ascii")
            i += 1
        elif tok in ("lowercase", "lower"):
            modifiers.add("lower")
            i += 1
        elif tok in ("uppercase", "upper"):
            modifiers.add("upper")
            i += 1
        else:
            break
    if i >= len(tokens):
        return None
    tok = tokens[i]
    if tok in ("numeric", "number", "numbers", "digit", "digits", "decimal"):
        cls = "[a-z0-9]" if "lower" in modifiers else (
            "[A-Z0-9]" if "upper" in modifiers else "[0-9]")
    elif tok in ("letter", "letters", "alpha", "alphabetic"):
        if "lower" in modifiers:
            cls = "[a-z]"
        elif "upper" in modifiers:
            cls = "[A-Z]"
        else:
            cls = "[A-Za-z]"
    elif tok in ("alnum", "alphanumeric"):
        if "lower" in modifiers:
            cls = "[a-z0-9]"
        elif "upper" in modifiers:
            cls = "[A-Z0-9]"
        else:
            cls = "[A-Za-z0-9]"
    elif tok in ("hex", "hexadecimal"):
        cls = "[0-9A-Fa-f]"
    else:
        return None
    return cls, i + 1


def _quantifier_at(tokens: list[str], start: int) -> tuple[str, int] | None:
    toks = tokens[start:]
    if not toks:
        return None

    def num(idx: int) -> int | None:
        return parse_number_token(toks[idx]) if idx < len(toks) else None

    if toks[:3] == ["zero", "or", "more"]:
        return "*", start + 3
    if toks[:3] == ["one", "or", "more"]:
        return "+", start + 3
    if len(toks) >= 2 and toks[0] == "between":
        if len(toks) >= 5 and toks[2] == "and":
            lo, hi = num(1), num(3)
            if lo is not None and hi is not None and 0 <= lo <= hi:
                return f"{{{lo},{hi}}}", start + 4
        return None
    for prefix in (["at", "least"], ["no", "fewer", "than"],
                   ["no", "less", "than"], ["minimum"], ["minimum", "of"]):
        if toks[:len(prefix)] == prefix:
            value = num(len(prefix))
            if value is not None and value >= 0:
                return f"{{{value},}}", start + len(prefix) + 1
    for prefix in (["at", "most"], ["no", "more", "than"], ["maximum"],
                   ["maximum", "of"], ["up", "to"]):
        if toks[:len(prefix)] == prefix:
            value = num(len(prefix))
            if value is not None and value >= 0:
                return f"{{0,{value}}}", start + len(prefix) + 1
    if toks[0] == "exactly":
        value = num(1)
        if value is not None and value >= 0:
            return f"{{{value}}}", start + 2
        return None
    value = num(0)
    if value is None:
        return None
    if len(toks) >= 3 and toks[1] == "or" and toks[2] == "more":
        return f"{{{value},}}", start + 3
    if len(toks) >= 3 and toks[1] == "or" and toks[2] in ("fewer", "less"):
        return f"{{0,{value}}}", start + 3
    if len(toks) >= 3 and toks[1] == "to":
        hi = num(2)
        if hi is not None and 0 <= value <= hi:
            return f"{{{value},{hi}}}", start + 3
    if value >= 0:
        return f"{{{value}}}", start + 1
    return None


def _parse_affix(tokens: list[str], start: int) -> tuple[str, int] | None:
    if start >= len(tokens):
        return None
    i = start
    optional = False
    if tokens[i] == "optional":
        optional = True
        i += 1
    if i >= len(tokens):
        return None
    direction = False
    if tokens[i] in ("leading", "prefix"):
        direction = True
        i += 1
    elif tokens[i] in ("trailing", "suffix"):
        direction = True
        i += 1
    elif i + 1 < len(tokens) and tokens[i] in ("starts", "starting",
                                               "ends", "ending") \
            and tokens[i + 1] == "with":
        direction = True
        i += 2
    if not direction and not optional:
        return None
    if i >= len(tokens):
        return None
    lit = _literal(tokens[i])
    if lit is None:
        return None
    piece = f"(?:{lit})?" if optional else lit
    return piece, i + 1


def _strip_prefix(tokens: list[str]) -> list[str]:
    i = 0
    while i < len(tokens) and tokens[i] in _PREFIX_WORDS:
        i += 1
    return tokens[i:]


def _consume_connector(tokens: list[str], start: int) -> int:
    i = start
    while i < len(tokens) and tokens[i] in _CONNECTOR_WORDS:
        i += 1
    return i


def class_token_to_regex(text: object) -> str | None:
    """Convert a standalone class/quantifier phrase to a regex (generic)."""
    tokens = _lex(normalize_text(text))
    while tokens and tokens[0] in {"the", "a", "an", "any", "each", "all",
                                   "of", "is", "are", "be", "must",
                                   "ascii"}:
        if tokens[0] == "ascii":
            break
        tokens = tokens[1:]
    if not tokens:
        return None
    quant = _quantifier_at(tokens, 0)
    if quant:
        qrx, idx = quant
        parsed_class = _class_at(tokens, idx)
        if parsed_class and parsed_class[1] == len(tokens):
            return parsed_class[0] + qrx
        return None
    parsed_class = _class_at(tokens, 0)
    if parsed_class and parsed_class[1] == len(tokens):
        return parsed_class[0] + "+"
    return None


def _parse_segmented(tokens: list[str]) -> str | None:
    if len(tokens) < 4:
        return None
    count = parse_number_token(tokens[0])
    if count is None or not (1 <= count <= MAX_COMPONENTS):
        return None
    rest = tokens[1:]

    def component_pattern(cls: str, sep: str) -> str:
        return re.escape(sep).join([f"{cls}+"] * count)

    # Form A: "<count> <sep>-separated <class> <noun>"
    if rest and rest[0] in _SEP_WORDS:
        sep = _SEP_WORDS[rest[0]]
        idx = 1
        if idx < len(rest) and rest[idx] in _SEP_VERBS:
            idx += 1
            if idx < len(rest) and rest[idx] == "by":
                idx += 1
        else:
            return None
        parsed_class = _class_at(rest, idx)
        if not parsed_class:
            return None
        cls, idx = parsed_class
        if idx + 1 != len(rest) or rest[idx] not in _COMPONENT_NOUNS:
            return None
        return component_pattern(cls, sep)

    parsed_class = _class_at(rest, 0)
    if not parsed_class:
        return None
    cls, idx = parsed_class
    # Form B: "<count> <class> <noun> separated/joined by <sep>"
    if idx < len(rest) and rest[idx] in _COMPONENT_NOUNS:
        idx += 1
        if idx >= len(rest) or rest[idx] not in _SEP_VERBS:
            return None
        idx += 1
        if idx >= len(rest) or rest[idx] != "by":
            return None
        idx += 1
        if idx + 1 != len(rest) or rest[idx] not in _SEP_WORDS:
            return None
        return component_pattern(cls, _SEP_WORDS[rest[idx]])
    # Form C: "<count> <class> <sep>-separated <noun>"
    if idx < len(rest) and rest[idx] in _SEP_WORDS:
        sep = _SEP_WORDS[rest[idx]]
        idx += 1
        if idx < len(rest) and rest[idx] in _SEP_VERBS:
            idx += 1
            if idx < len(rest) and rest[idx] == "by":
                idx += 1
        if idx + 1 != len(rest) or rest[idx] not in _COMPONENT_NOUNS:
            return None
        return component_pattern(cls, sep)
    return None


def _parse_quantified_clause(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    # Prefix affix + connector + quantified class.
    affix = _parse_affix(tokens, 0)
    if affix:
        piece, idx = affix
        idx = _consume_connector(tokens, idx)
        quant = _quantifier_at(tokens, idx)
        if quant:
            qrx, idx = quant
            parsed_class = _class_at(tokens, idx)
            if parsed_class and parsed_class[1] == len(tokens):
                return piece + parsed_class[0] + qrx
        return None
    quant = _quantifier_at(tokens, 0)
    if quant:
        qrx, idx = quant
        parsed_class = _class_at(tokens, idx)
        if not parsed_class:
            return None
        cls, idx = parsed_class
        if idx == len(tokens):
            return cls + qrx
        idx = _consume_connector(tokens, idx)
        affix = _parse_affix(tokens, idx)
        if affix and affix[1] == len(tokens):
            return cls + qrx + affix[0]
    return None


def _parse_clause(tokens: list[str], *, allow_affix_only: bool = False
                  ) -> tuple[str, bool] | None:
    if not tokens:
        return None
    tokens = _strip_prefix(tokens)
    if not tokens:
        return None
    segmented = _parse_segmented(tokens)
    if segmented:
        return segmented, True
    quantified = _parse_quantified_clause(tokens)
    if quantified:
        return quantified, True
    if allow_affix_only:
        affix = _parse_affix(tokens, 0)
        if affix and affix[1] == len(tokens):
            return affix[0], False
    return None


def _parse_clauses_composed(tokens: list[str]) -> str | None:
    parts: list[list[str]] = [[]]
    for tok in tokens:
        if tok in {",", ";", "."}:
            if parts[-1]:
                parts.append([])
        else:
            parts[-1].append(tok)
    parts = [part for part in parts if part]
    if len(parts) < 2:
        return None
    pieces: list[str] = []
    has_content = False
    for part in parts:
        parsed = _parse_clause(part, allow_affix_only=True)
        if not parsed:
            return None
        rx, content = parsed
        pieces.append(rx)
        has_content = has_content or content
    if not has_content:
        return None
    pattern = "".join(pieces)
    return pattern if len(pattern) <= MAX_GRAMMAR_CHARS and _compiles(
        pattern) else None


def _parse_clause_text(text: str) -> str | None:
    raw = normalize_text(text).strip(" .;")
    if not raw or re.search(r"\bone\s+of\b|\beither\b", raw, re.I):
        return None
    tokens = _lex(raw)
    if not tokens:
        return None
    stripped = _strip_prefix(tokens)
    direct = _parse_clause(stripped, allow_affix_only=False)
    if direct:
        pattern = direct[0]
        if len(pattern) <= MAX_GRAMMAR_CHARS and _compiles(pattern):
            return pattern
    return _parse_clauses_composed(stripped)


def parse_grammar_from_text(text: str) -> str | None:
    raw = normalize_text(text)
    if not raw:
        return None
    for match in re.finditer(
            r"`([^`]{1,%d})`|'([^']{1,%d})'|\"([^\"]{1,%d})\""
            % ((MAX_GRAMMAR_CHARS,) * 3), raw):
        content = match.group(1) or match.group(2) or match.group(3)
        if content and re.search(r"\[[^\]]+\]|\\d|\{\d|\+|\*", content):
            rx = template_to_regex(content)
            if rx:
                return rx
    clauses = re.split(r"[;\n]+|(?<=[a-z0-9)])\.\s+(?=[A-Z])", raw)
    for clause in clauses:
        rx = _parse_clause_text(clause)
        if rx:
            return rx
    return None
