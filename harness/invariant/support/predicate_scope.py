"""Generic parameter-scoped splitting for multi-argument constraint clauses.

A rejection clause may constrain several parameters independently, e.g.
"p and q must be ints >= 0 and r must be an int in 0..100".  Predicates parsed
from such a clause must be scoped to the coordinated parameter group that owns
the constraint phrase, not broadcast to every parameter named in the clause.
This helper uses generic parameter mention positions and connector-only gaps to
recover those groups without domain-specific vocabulary.
"""
from __future__ import annotations

import re

_COORD_GAP_RE = re.compile(
    r"(?:[\s,;:&/]+|\b(?:and|or|both|all|as|well)\b)+", re.I)
_EXPLICIT_COORD_RE = re.compile(r",|;|&|\band\b|\bor\b", re.I)
_TAIL_CONSTRAINT_RE = re.compile(
    r"\s+(?:is|are|must|not|>=|<=|>|<|\d)", re.I)


def _candidate_spans(text: str,
                     param_names: list[str]) -> list[tuple[int, int, str, str]]:
    low = str(text or "").lower()
    spans: list[tuple[int, int, str, str]] = []
    for name in param_names:
        lname = str(name).lower()
        if not lname:
            continue
        for match in re.finditer(
                rf"(?<![a-z0-9_]){re.escape(lname)}(?![a-z0-9_])", low):
            spans.append((match.start(), match.end(), str(name), lname))
    spans.sort(key=lambda item: (item[0], item[1]))
    return spans


def _connector_only(gap: str) -> bool:
    if not _EXPLICIT_COORD_RE.search(gap):
        return False
    return _COORD_GAP_RE.sub("", gap) == ""


def find_param_mentions(text: str,
                        param_names: list[str]
                        ) -> list[tuple[int, int, str]]:
    """Return accepted (start, end, name) parameter mentions in text."""
    low = str(text or "").lower()
    spans = _candidate_spans(low, param_names)
    accepted: list[tuple[int, int, str, str]] = []
    for span in spans:
        start, end, _name, lname = span
        if len(lname) > 1 or _TAIL_CONSTRAINT_RE.match(low[end:]):
            accepted.append(span)
    changed = True
    while changed:
        changed = False
        for span in spans:
            if span in accepted:
                continue
            if len(span[3]) != 1:
                continue
            for other in list(accepted):
                if other[0] == span[0]:
                    continue
                if other[0] < span[0]:
                    gap = low[other[1]:span[0]]
                else:
                    gap = low[span[1]:other[0]]
                if _connector_only(gap):
                    accepted.append(span)
                    changed = True
                    break
    accepted.sort(key=lambda item: (item[0], item[1]))
    return [(start, end, name) for start, end, name, _lname in accepted]


def mentioned_params(text: str, param_names: list[str]) -> list[str]:
    found = {name for _start, _end, name in find_param_mentions(
        text, param_names)}
    return [str(name) for name in param_names if str(name) in found]


def protect_param_coordinators(text: str, param_names: list[str]) -> str:
    """Replace comma/'or' separators inside a coordinated parameter list.

    Clause-level splitting on commas or "or" must not break a coordinated list
    of parameter names ("p, q and r must ..." / "p or q must ...").  Only gaps
    that contain nothing but coordination tokens between two parameter mentions
    are normalized to " and ".
    """
    spans = find_param_mentions(text, param_names)
    if len(spans) < 2:
        return text
    parts: list[str] = []
    cursor = 0
    for prev, cur in zip(spans, spans[1:]):
        gap = text[prev[1]:cur[0]]
        if not _connector_only(gap):
            continue
        if not ("," in gap or re.search(r"\bor\b", gap, re.I)):
            continue
        parts.append(text[cursor:prev[1]])
        parts.append(" and ")
        cursor = cur[0]
    parts.append(text[cursor:])
    return "".join(parts)


def split_parameter_scopes(text: str, param_names: list[str]) -> list[str]:
    """Split a clause part into scopes with one coordinated subject group each."""
    spans = find_param_mentions(text, param_names)
    if len(spans) <= 1:
        return [text] if str(text or "").strip() else []
    boundaries: list[int] = []
    prev = spans[0]
    for span in spans[1:]:
        gap = str(text)[prev[1]:span[0]]
        if not _connector_only(gap):
            boundaries.append(span[0])
        prev = span
    if not boundaries:
        return [text]
    out: list[str] = []
    start = 0
    for boundary in boundaries:
        chunk = str(text)[start:boundary].strip(" ,;")
        if chunk:
            out.append(chunk)
        start = boundary
    tail = str(text)[start:].strip(" ,;")
    if tail:
        out.append(tail)
    return out or [text]
