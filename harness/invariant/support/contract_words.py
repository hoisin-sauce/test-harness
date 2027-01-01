"""Closed-world structural vocabulary for public descriptor/rejection prose.

Residual analysis is allowlist based: only generic structural grammar words
(types, containers, character classes, format structure, quantifiers, and
rejection framing) are ignored.  Any unrecognized word is left as residual so
unmodeled semantics remain advisory/fail-closed instead of being silently
treated as modeled.  This module deliberately contains no task/domain words.
"""
from __future__ import annotations

import re

from . import constraint_model as cm

_NUM_WORD = (r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|"
             r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
             r"seventeen|eighteen|nineteen|twenty|thirty)")
NUMBER_WORDS = frozenset(cm.NUM_WORDS)

# Generic grammatical/structural words.  Anything outside this closed set
# (and outside numeric/format-class tokens) is residual unmodeled prose.
STRUCTURAL_WORDS = frozenset("""
a an the is are be been being was were must should shall may might can could
will would has have had do does did to of in on at for from by with without
and or nor not no if when whenever otherwise else then than as that this
these those it its they them their there here also only just all any every
each both other others such same
followed preceded plus
non empty blank whitespace optional nullable null none
type types kind kinds
string strings str strs text texts value values input inputs output outputs
code codes identifier identifiers name names label labels
list lists tuple tuples dict dicts set sets sequence sequences mapping mappings
map maps collection collections container containers element elements item items
entry entries pair pairs endpoint endpoints row rows key keys first second
member members
char chars character characters digit digits letter letters alpha alphabetic
alnum alphanumeric numeric number numbers ascii unicode
integer integers int ints float floats bool bools boolean booleans
length lengths size sizes long short longer shorter maximum minimum max min
least most fewer less more up down between
positive negative strictly integral whole valued
zero zeros leading trailing
valid invalid allowed permitted disallowed forbidden rejected reject rejects
refusing refused bad wrong malformed unexpected incorrect
raises raise raised raising error errors exception exceptions warning warnings
fail fails failed failure
argument arguments arg args parameter parameters param params
provided given supplied passed
contain contains containing consist consists consisting composed composition
made up
return returns returned returning result results
""".split())

# Format-specific structural words are only ignored as residual words when a
# validated format predicate/grammar exists, so format-shaped wording is not
# silently treated as modeled without one.
FORMAT_STRUCTURAL_WORDS = frozenset("""
form forms format formats formatted grammar grammars pattern patterns
template templates regex regexes separator separators separated delimited
delimiter delimiters joined divided split dot dots period periods point points
hyphen hyphens dash dashes colon colons slash slashes comma commas underscore
underscores pipe pipes space spaces component components part parts field
fields segment segments chunk chunks block blocks section sections slot slots
piece pieces group groups token tokens prefix prefixes suffix suffixes
""".split())

# Character-class words used by the structured/format grammar parser.  These
# are only ignored as residual words when a validated format predicate exists.
FORMAT_CLASS_WORDS = frozenset("""
numeric number numbers digit digits decimal alpha alphabetic letter letters
alnum alphanumeric lowercase lower uppercase upper hexadecimal hex
""".split())

# Recognized numeric/length quantifier phrases.  Only these phrase shapes are
# consumed so words like "exact" in unparsed prose remain residual.
_QUANTIFIER_PATTERNS = (
    rf"\bnot\s+exactly\s+{_NUM_WORD}\s+(?:ascii\s+)?"
    r"(?:characters?|chars?|digits?|letters?)\b",
    rf"\b(?:exactly|exact)\s+(?:length\s+(?:of\s+)?)?{_NUM_WORD}\b",
    rf"\b(?:at\s+least|at\s+most|no\s+(?:fewer|less|more)\s+than|"
    rf"minimum(?:\s+of)?|maximum(?:\s+of)?|up\s+to|longer\s+than|"
    rf"shorter\s+than|more\s+than|less\s+than|greater\s+than|"
    rf"fewer\s+than)\s+{_NUM_WORD}\b",
    rf"\bbetween\s+{_NUM_WORD}\s+and\s+{_NUM_WORD}\b",
    rf"\b{_NUM_WORD}\s*(?:to|\.\.)\s*{_NUM_WORD}\b",
)


def _strip_quantifier_phrases(text: str) -> str:
    work = str(text or "")
    for pattern in _QUANTIFIER_PATTERNS:
        work = re.sub(pattern, " ", work, flags=re.I)
    return work


def residual_tokens(text: object, *, extra_covered: object = (),
                    allow_format_class: bool = False,
                    allow_format_words: bool = False) -> list[str]:
    """Return unrecognized semantic tokens left after structural parsing."""
    work = _strip_quantifier_phrases(str(text or "").lower())
    work = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", " ", work)
    covered = {str(word).lower() for word in extra_covered or ()}
    out: list[str] = []
    if re.search(r"\b(?:one\s+of|either)\b", work):
        out.append("alternation")
    for token in re.findall(r"[a-z0-9_]+", work):
        if token.isdigit() or token in NUMBER_WORDS:
            continue
        if token in covered or token in STRUCTURAL_WORDS:
            continue
        if allow_format_words and token in FORMAT_STRUCTURAL_WORDS:
            continue
        if allow_format_class and token in FORMAT_CLASS_WORDS:
            continue
        if token not in out:
            out.append(token)
    return out


def has_unmodeled_residual(text: object, *, extra_covered: object = (),
                           allow_format_class: bool = False,
                           allow_format_words: bool = False) -> bool:
    return bool(residual_tokens(
        text, extra_covered=extra_covered,
        allow_format_class=allow_format_class,
        allow_format_words=allow_format_words))
