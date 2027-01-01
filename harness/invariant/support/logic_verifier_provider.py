"""Prompted and fake providers for the constrained logic verifier.

No network, GPU, or real model calls are made here.  ``PromptedVerifierProvider``
accepts only an injected ``chat_fn`` callable (tests inject deterministic fakes
or lightweight scripted callables) and ``FakeVerifierProvider`` is a fully
deterministic in-memory stub for CPU tests and dry runs.

Provider interface::

    score_segments(segments, context) -> list[VerifierScore]

``context`` holds only public excerpt fields (``contract_excerpt``,
``invariant_excerpt``, ``test_name``, ``test_excerpt``, ``preceding_summary``)
plus an optional internal ``max_tokens`` generation cap.  The prompt builder
includes only those public excerpts and the segment under review; any other
context key is ignored.

Raw output parsing accepts:
- an exact single label token (``APPROVE``/``DISAPPROVE``/``UNSUPPORTED``),
- JSON with ``label`` and/or allowed-label probabilities,
- mappings/lists with probability or logprob/token-probability entries.

Missing probabilities with a valid label yield a clearly flagged
``label_only`` score (``labels=None``).  Malformed/missing probabilities,
unknown labels, empty output, and non-text payloads yield ``unsupported``
(never invented confidence).
"""
from __future__ import annotations

import ast
import inspect
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from .logic_verifier import (
    LABEL_APPROVE,
    LABEL_DISAPPROVE,
    LABEL_UNSUPPORTED,
    LABEL_KEYS,
    LABEL_TO_KEY,
    LABELS,
    MAX_TOKENS_PER_SEGMENT,
    PROMPT_VERSION,
    SCORER_FAKE,
    SCORER_PROMPTED,
    STATUS_ERROR,
    STATUS_LABEL_ONLY,
    STATUS_SCORED,
    STATUS_TIMEOUT,
    STATUS_UNSUPPORTED,
    VerifierScore,
    estimate_tokens,
    finite_float,
    label_key,
    make_label_only_score,
    make_scored_score,
    make_unsupported_score,
    normalize_probabilities,
    normalize_segment,
    normalize_segments,
    parse_label,
    top_label,
)
from .logic_verifier_safety import (
    MAX_OUTPUT_NESTING, clamp_int, coerce_budget, coerce_token_count,
    sanitize_verifier_score,
)

_CHAT_ERRORS = (
    TimeoutError, OSError, RuntimeError, ValueError, TypeError, KeyError,
    IndexError, AttributeError, ArithmeticError, MemoryError, RecursionError,
)

_PROBABILITY_KEYS = (
    "probabilities", "label_probabilities", "probs", "token_probabilities",
    "labels",
)
_LOGPROB_KEYS = ("logprobs", "label_logprobs", "token_logprobs")
_TEXT_KEYS = ("content", "text", "output", "reply", "label_text")

_SYSTEM_PROMPT = (
    "You are a constrained logic verifier. Judge only the single segment "
    "under review using the provided public contract/invariant excerpt and "
    "test context. Reply with exactly one label token from: APPROVE, "
    "DISAPPROVE, UNSUPPORTED. Output nothing else: no explanation, no "
    "punctuation, no markdown."
)
_LABEL_GUIDE = (
    "APPROVE = internally consistent and supported by the provided context; "
    "DISAPPROVE = likely logical, arithmetic, or consistency contradiction; "
    "UNSUPPORTED = cannot judge from the provided context or lacks a "
    "reliable basis."
)


@dataclass(frozen=True)
class ParsedScorerOutput:
    """Normalized result of parsing one raw provider payload."""

    status: str = STATUS_UNSUPPORTED
    label: str | None = None
    labels: dict[str, float] | None = None
    detail: str = ""
    tokens: int | None = None


def _extract_token_count(raw: object) -> int | None:
    if not isinstance(raw, Mapping):
        return None
    for key in ("tokens", "total_tokens", "completion_tokens", "predicted_n"):
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        num = finite_float(value)
        if num is not None and num >= 0.0:
            return coerce_token_count(value, default=0)
    for container_key in ("usage", "timings"):
        container = raw.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for key in ("total_tokens", "completion_tokens", "predicted_n"):
            value = container.get(key)
            if isinstance(value, bool):
                continue
            num = finite_float(value)
            if num is not None and num >= 0.0:
                return coerce_token_count(value, default=0)
    return None


def _normalize_token_records(records: Sequence, *,
                             log_scale: bool = False
                             ) -> dict[str, float] | None:
    values: dict[str, float] = {}
    record_scale: bool | None = None
    for record in records:
        if not isinstance(record, Mapping):
            return None
        has_prob = "probability" in record or "prob" in record
        has_log = "logprob" in record
        if has_prob and has_log:
            return None
        if has_prob:
            if log_scale:
                return None
            raw_value = (record.get("probability")
                         if "probability" in record else record.get("prob"))
            scale_log = False
        elif has_log:
            raw_value = record.get("logprob")
            scale_log = True
        else:
            return None
        if record_scale is None:
            record_scale = scale_log
        elif record_scale != scale_log:
            return None
        if not isinstance(raw_value, (int, float, str)) or isinstance(
                raw_value, bool):
            return None
        num = finite_float(raw_value)
        if num is None:
            return None
        if scale_log:
            if num > 0.0:
                return None
            num = math.exp(num)
        elif num < 0.0:
            return None
        if not math.isfinite(num):
            return None
        token = record.get("token")
        if token is None:
            token = record.get("label", record.get("text"))
        key = label_key(token)
        if key is None:
            continue
        values[key] = values.get(key, 0.0) + num
    if set(values.keys()) != set(LABEL_KEYS):
        return None
    return normalize_probabilities(values)


def _extract_probabilities(raw: Mapping) -> tuple[dict[str, float] | None, str]:
    prob_present = any(
        key in raw and raw.get(key) is not None for key in _PROBABILITY_KEYS)
    log_present = any(
        key in raw and raw.get(key) is not None for key in _LOGPROB_KEYS)
    if prob_present and log_present:
        return None, "invalid_probabilities"
    for key in _PROBABILITY_KEYS:
        if key not in raw or raw.get(key) is None:
            continue
        value = raw.get(key)
        if isinstance(value, Mapping):
            probs = normalize_probabilities(value, log_scale=False)
        elif isinstance(value, (list, tuple)):
            probs = _normalize_token_records(value, log_scale=False)
        else:
            probs = None
        return (probs, "") if probs is not None else (None, "invalid_probabilities")
    for key in _LOGPROB_KEYS:
        if key not in raw or raw.get(key) is None:
            continue
        value = raw.get(key)
        if isinstance(value, Mapping):
            probs = normalize_probabilities(value, log_scale=True)
        elif isinstance(value, (list, tuple)):
            probs = _normalize_token_records(value, log_scale=True)
        else:
            probs = None
        return (probs, "") if probs is not None else (None, "invalid_probabilities")
    direct: dict[str, object] = {}
    for key, value in raw.items():
        key_name = label_key(key)
        if key_name is not None and key_name not in direct:
            direct[key_name] = value
    if len(direct) == 3:
        probs = normalize_probabilities(direct, log_scale=False)
        return (probs, "") if probs is not None else (None, "invalid_probabilities")
    return None, ""


def _label_result(label_text: object, tokens: int | None) -> ParsedScorerOutput:
    parsed = parse_label(label_text)
    if parsed is None:
        return ParsedScorerOutput(
            status=STATUS_UNSUPPORTED, detail="unknown_label", tokens=tokens)
    if parsed == LABEL_UNSUPPORTED:
        return ParsedScorerOutput(
            status=STATUS_UNSUPPORTED, label=LABEL_UNSUPPORTED,
            detail="provider_unsupported", tokens=tokens)
    return ParsedScorerOutput(
        status=STATUS_LABEL_ONLY, label=parsed,
        detail="label_only_no_probabilities", tokens=tokens)


_PARSE_BOUNDARY_ERRORS = (RecursionError, MemoryError, ValueError)


def parse_provider_output(raw: object) -> ParsedScorerOutput:
    """Parse raw provider output into a label/probability result."""
    try:
        return _parse_provider_output(raw, 0)
    except _PARSE_BOUNDARY_ERRORS:
        return ParsedScorerOutput(
            status=STATUS_UNSUPPORTED, detail="malformed_output")


def _parse_provider_output(raw: object, depth: int) -> ParsedScorerOutput:
    if depth >= MAX_OUTPUT_NESTING:
        return ParsedScorerOutput(
            status=STATUS_UNSUPPORTED, detail="nesting_too_deep")
    tokens = _extract_token_count(raw)
    if isinstance(raw, VerifierScore):
        safe_score = sanitize_verifier_score(raw)
        return ParsedScorerOutput(
            status=safe_score.status, label=safe_score.label,
            labels=safe_score.labels, detail=safe_score.detail,
            tokens=tokens)
    if isinstance(raw, Mapping):
        if raw.get("error"):
            return ParsedScorerOutput(
                status=STATUS_UNSUPPORTED,
                detail=str(raw.get("error"))[:200], tokens=tokens)
        probs, prob_error = _extract_probabilities(raw)
        if prob_error:
            return ParsedScorerOutput(
                status=STATUS_UNSUPPORTED, detail=prob_error, tokens=tokens)
        if probs is not None:
            return ParsedScorerOutput(
                status=STATUS_SCORED, label=top_label(probs), labels=probs,
                tokens=tokens)
        for key in _TEXT_KEYS:
            if isinstance(raw.get(key), str):
                nested = _parse_provider_output(raw[key], depth + 1)
                return ParsedScorerOutput(
                    status=nested.status, label=nested.label,
                    labels=nested.labels, detail=nested.detail,
                    tokens=(tokens if tokens is not None else nested.tokens))
        if "label" in raw:
            return _label_result(raw.get("label"), tokens)
        return ParsedScorerOutput(
            status=STATUS_UNSUPPORTED, detail="missing_label", tokens=tokens)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ParsedScorerOutput(
                status=STATUS_UNSUPPORTED, detail="empty_output",
                tokens=tokens if tokens is not None else 0)
        if text[0] in "{[":
            try:
                parsed_json = json.loads(text)
            except (json.JSONDecodeError, TypeError, ValueError,
                    RecursionError, MemoryError):
                return ParsedScorerOutput(
                    status=STATUS_UNSUPPORTED, detail="malformed_json",
                    tokens=tokens)
            nested = _parse_provider_output(parsed_json, depth + 1)
            return ParsedScorerOutput(
                status=nested.status, label=nested.label,
                labels=nested.labels, detail=nested.detail,
                tokens=(tokens if tokens is not None else nested.tokens))
        return _label_result(text, tokens)
    return ParsedScorerOutput(
        status=STATUS_UNSUPPORTED, detail="non_text_output", tokens=tokens)


def _raw_output_text(raw: object) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        for key in _TEXT_KEYS:
            value = raw.get(key)
            if isinstance(value, str):
                return value
        return str(raw.get("label") or "")
    return ""


def score_from_raw(segment: object, raw: object, *, scorer: str,
                   model_id: str = "", budget_used: Mapping | None = None,
                   prompt_tokens: int = 0,
                   default_tokens: int | None = None) -> VerifierScore:
    """Convert arbitrary provider output into a ``VerifierScore`` record."""
    seg = normalize_segment(segment)
    parsed = parse_provider_output(raw)
    tokens = parsed.tokens
    if tokens is not None:
        tokens = coerce_token_count(tokens)
    elif default_tokens is not None:
        tokens = coerce_token_count(default_tokens)
    else:
        tokens = coerce_token_count(
            coerce_token_count(prompt_tokens)
            + estimate_tokens(seg.get("text"))
            + estimate_tokens(_raw_output_text(raw)))
    budget = dict(budget_used or {})
    if "segments" not in budget:
        budget["segments"] = 1
    if "tokens" not in budget or budget.get("tokens") is None:
        budget["tokens"] = tokens
    else:
        budget["tokens"] = coerce_token_count(budget.get("tokens"))
    budget = coerce_budget(budget)
    if parsed.status == STATUS_SCORED and parsed.labels is not None:
        return make_scored_score(
            seg, parsed.labels, scorer=scorer, model_id=model_id,
            budget_used=budget)
    if parsed.status == STATUS_LABEL_ONLY and parsed.label in (
            LABEL_APPROVE, LABEL_DISAPPROVE):
        return make_label_only_score(
            seg, parsed.label, scorer=scorer, model_id=model_id,
            budget_used=budget, detail=parsed.detail)
    status = parsed.status if parsed.status in (
        STATUS_ERROR, STATUS_TIMEOUT, STATUS_UNSUPPORTED
    ) else STATUS_UNSUPPORTED
    return make_unsupported_score(
        seg, status=status, scorer=scorer, model_id=model_id,
        budget_used=budget, detail=parsed.detail)


# ---------------------------------------------------------------------------
# Public context extraction and test segment selection
# ---------------------------------------------------------------------------

def _contract_excerpt(contract: object, limit: int) -> str:
    if not isinstance(contract, Mapping):
        text = "" if contract is None else str(contract)
        return text.strip()[:limit]
    parts: list[str] = []
    for key in ("summary", "description", "notes"):
        value = contract.get(key)
        if value:
            parts.append(str(value).strip())
    exports = contract.get("exports")
    if isinstance(exports, (list, tuple)):
        for entry in exports:
            if not isinstance(entry, Mapping):
                continue
            fields: list[str] = []
            for key in ("module", "symbol", "kind", "signature", "returns"):
                value = entry.get(key)
                if value:
                    fields.append(f"{key}: {value}")
            for key in ("behavior", "raises", "rules"):
                value = entry.get(key)
                if isinstance(value, (list, tuple)):
                    items = [str(item).strip() for item in value
                             if str(item).strip()]
                elif value:
                    items = [str(value).strip()]
                else:
                    items = []
                if items:
                    fields.append(f"{key}: {'; '.join(items)}")
            if fields:
                parts.append(" | ".join(fields))
    return "\n".join(parts)[:limit]


def _invariant_excerpt(invariants: object, limit: int) -> str:
    if invariants is None:
        return ""
    if isinstance(invariants, (Mapping, str)):
        items = [invariants]
    elif isinstance(invariants, (list, tuple)):
        items = list(invariants)
    else:
        items = [invariants]
    parts: list[str] = []
    for inv in items:
        if isinstance(inv, Mapping):
            statement = str(inv.get("statement") or inv.get("text") or "").strip()
            inv_id = str(inv.get("id") or "").strip()
            if statement:
                parts.append(f"{inv_id}: {statement}" if inv_id else statement)
        elif isinstance(inv, str) and inv.strip():
            parts.append(inv.strip())
    return "\n".join(parts)[:limit]


def build_public_context(contract: object, invariants: object, test: object,
                         *, context_chars: int = 4000,
                         preceding_summary: str = "") -> dict:
    """Extract only public contract/invariant/test excerpts for prompting."""
    limit = max(200, int(context_chars))
    if isinstance(test, Mapping):
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
    else:
        name = "test"
        code = "" if test is None else str(test)
    return {
        "test_name": name,
        "test_excerpt": code[:limit],
        "contract_excerpt": _contract_excerpt(contract, limit),
        "invariant_excerpt": _invariant_excerpt(invariants, limit),
        "preceding_summary": str(preceding_summary or "")[:limit],
    }


def _is_raises_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == "raises"
    if isinstance(func, ast.Name):
        return func.id == "raises"
    return False


def segments_from_test(test: object, *, max_segments: int = 8,
                       max_chars: int = 1000) -> list[dict]:
    """Build bounded assertion segments from a test dict/code (public only)."""
    cap = max(0, int(max_segments))
    if cap == 0:
        return []
    if isinstance(test, Mapping):
        predefined = test.get("segments")
        if isinstance(predefined, (list, tuple)):
            return normalize_segments(predefined)[:cap]
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
    else:
        name = "test"
        code = "" if test is None else str(test)
    lines = code.splitlines()
    spans: list[tuple[int, int]] = []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                spans.append((node.lineno, node.end_lineno or node.lineno))
            elif isinstance(node, ast.With):
                if any(_is_raises_call(sub) for sub in ast.walk(node)):
                    spans.append((node.lineno, node.end_lineno or node.lineno))
    segments: list[dict] = []
    for start, end in sorted(set(spans)):
        if start < 1 or end < start:
            continue
        text = "\n".join(lines[start - 1:end]).strip()
        if not text:
            continue
        segments.append({
            "segment_id": f"{name}:{start}-{end}",
            "kind": "assertion",
            "text": text[:max(1, int(max_chars))],
        })
        if len(segments) >= cap:
            return segments
    if segments:
        return segments
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("assert ") or "pytest.raises(" in stripped:
            segments.append({
                "segment_id": f"{name}:{lineno}-{lineno}",
                "kind": "assertion",
                "text": stripped[:max(1, int(max_chars))],
            })
            if len(segments) >= cap:
                break
    return segments


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_verifier_prompt(segment: object, context: Mapping | None = None, *,
                          max_segment_chars: int = 2000,
                          max_chars: int = 4000) -> list[dict]:
    """Build a single-label prompt from public excerpts plus the segment."""
    seg = normalize_segment(segment)
    ctx = dict(context) if isinstance(context, Mapping) else {}
    cap = max(200, int(max_chars))
    seg_cap = max(50, int(max_segment_chars))
    sections: list[str] = []
    contract = str(ctx.get("contract_excerpt") or "").strip()
    if contract:
        sections.append("PUBLIC CONTRACT EXCERPT:\n" + contract[:cap])
    invariant = str(ctx.get("invariant_excerpt") or "").strip()
    if invariant:
        sections.append("INVARIANT EXCERPT:\n" + invariant[:cap])
    test_name = str(ctx.get("test_name") or "").strip()
    if test_name:
        sections.append("TEST NAME: " + test_name[:200])
    test_excerpt = str(ctx.get("test_excerpt") or "").strip()
    if test_excerpt:
        sections.append("TEST EXCERPT:\n" + test_excerpt[:cap])
    preceding = str(ctx.get("preceding_summary") or "").strip()
    if preceding:
        sections.append("PRECEDING SEGMENT SUMMARY:\n" + preceding[:cap])
    segment_text = str(seg.get("text") or "").strip()[:seg_cap]
    sections.append(
        f"SEGMENT UNDER REVIEW ({seg.get('kind')}, {seg.get('segment_id')}):\n"
        + segment_text)
    sections.append(
        "Reply with exactly one label token: APPROVE, DISAPPROVE, or "
        "UNSUPPORTED.")
    system = _SYSTEM_PROMPT + " " + _LABEL_GUIDE
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def _call_chat(chat_fn: Callable, messages: list[dict],
               max_tokens: int) -> object:
    try:
        signature = inspect.signature(chat_fn)
    except (TypeError, ValueError):
        return chat_fn(messages, max_tokens=max_tokens)
    params = signature.parameters
    accepts_kw = ("max_tokens" in params
                  or any(p.kind == inspect.Parameter.VAR_KEYWORD
                         for p in params.values()))
    if accepts_kw:
        return chat_fn(messages, max_tokens=max_tokens)
    return chat_fn(messages)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

class PromptedVerifierProvider:
    """Zero-shot prompted provider using only an injected chat/scoring fn."""

    def __init__(self, chat_fn: Callable | None = None, *,
                 model_id: str = "prompted", scorer: str = SCORER_PROMPTED,
                 version: str = PROMPT_VERSION,
                 max_segment_chars: int = 2000,
                 context_chars: int = 4000,
                 cache_identity: str | None = None,
                 cache_namespace: str | None = None) -> None:
        if chat_fn is not None and not callable(chat_fn):
            raise TypeError("chat_fn must be callable or None")
        self.chat_fn = chat_fn
        self.model_id = str(model_id)
        self.scorer = str(scorer)
        self.version = str(version)
        self.max_segment_chars = max(50, int(max_segment_chars))
        self.context_chars = max(200, int(context_chars))
        self.cache_identity = str(cache_identity or "").strip()
        self.cache_namespace = str(cache_namespace or "").strip()

    def build_prompt(self, segment: object,
                     context: Mapping | None = None) -> list[dict]:
        return build_verifier_prompt(
            segment, context, max_segment_chars=self.max_segment_chars,
            max_chars=self.context_chars)

    def prompt_text(self, segment: object,
                    context: Mapping | None = None) -> str:
        return "\n".join(
            f"{item.get('role')}: {item.get('content')}"
            for item in self.build_prompt(segment, context))

    def score_segments(self, segments: object,
                       context: Mapping | None = None
                       ) -> list[VerifierScore]:
        segs = normalize_segments(segments)
        ctx = dict(context) if isinstance(context, Mapping) else {}
        max_tokens = clamp_int(
            ctx.get("max_tokens", 256), 256, minimum=1,
            maximum=MAX_TOKENS_PER_SEGMENT)
        results: list[VerifierScore] = []
        for seg in segs:
            prompt = self.build_prompt(seg, ctx)
            prompt_text = "\n".join(
                f"{item.get('role')}: {item.get('content')}"
                for item in prompt)
            prompt_tokens = estimate_tokens(prompt_text)
            if self.chat_fn is None:
                results.append(make_unsupported_score(
                    seg, scorer=self.scorer, model_id=self.model_id,
                    budget_used={"segments": 1, "tokens": 0},
                    detail="no_scorer_configured"))
                continue
            try:
                raw = _call_chat(self.chat_fn, prompt, max_tokens)
            except TimeoutError as exc:
                results.append(make_unsupported_score(
                    seg, status=STATUS_TIMEOUT, scorer=self.scorer,
                    model_id=self.model_id,
                    budget_used={"segments": 1, "tokens": prompt_tokens},
                    detail=str(exc)[:200] or "timeout"))
                continue
            except _CHAT_ERRORS as exc:
                results.append(make_unsupported_score(
                    seg, status=STATUS_ERROR, scorer=self.scorer,
                    model_id=self.model_id,
                    budget_used={"segments": 1, "tokens": prompt_tokens},
                    detail=f"{type(exc).__name__}: {exc}"[:200]))
                continue
            results.append(score_from_raw(
                seg, raw, scorer=self.scorer, model_id=self.model_id,
                prompt_tokens=prompt_tokens))
        return results


class FakeVerifierProvider:
    """Deterministic stub provider for CPU tests and dry runs."""

    def __init__(self, responses: object = None, *,
                 default: object = LABEL_UNSUPPORTED,
                 model_id: str = "fake-model", scorer: str = SCORER_FAKE,
                 version: str = PROMPT_VERSION,
                 tokens_per_segment: int = 16,
                 cache_identity: str | None = None,
                 cache_namespace: str | None = None) -> None:
        self.responses = {} if responses is None else responses
        self.default = default
        self.model_id = str(model_id)
        self.scorer = str(scorer)
        self.version = str(version)
        self.tokens_per_segment = max(0, int(tokens_per_segment))
        self.cache_identity = str(cache_identity or "").strip()
        self.cache_namespace = str(cache_namespace or "").strip()
        self.calls: list[dict] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def _lookup(self, segment: Mapping, context: Mapping) -> object:
        if callable(self.responses):
            return self.responses(segment, context)
        if isinstance(self.responses, Mapping):
            segment_id = str(segment.get("segment_id"))
            if segment_id in self.responses:
                return self.responses[segment_id]
            return self.default
        return self.default

    def score_segments(self, segments: object,
                       context: Mapping | None = None
                       ) -> list[VerifierScore]:
        segs = normalize_segments(segments)
        ctx = dict(context) if isinstance(context, Mapping) else {}
        results: list[VerifierScore] = []
        for seg in segs:
            self.calls.append({
                "segment_id": seg.get("segment_id"),
                "kind": seg.get("kind"),
                "max_tokens": ctx.get("max_tokens"),
                "context_keys": sorted(str(key) for key in ctx.keys()),
            })
            raw = self._lookup(seg, ctx)
            if isinstance(raw, BaseException):
                raise raw
            if isinstance(raw, type) and issubclass(raw, BaseException):
                raise raw("scripted provider error")
            if isinstance(raw, VerifierScore) or (
                    isinstance(raw, Mapping) and "status" in raw
                    and ("label" in raw or "labels" in raw)):
                try:
                    score = sanitize_verifier_score(
                        raw, segment=seg, scorer=self.scorer,
                        model_id=self.model_id)
                    budget = dict(score.budget_used)
                    budget.setdefault("segments", 1)
                    budget.setdefault("tokens", self.tokens_per_segment)
                    score = replace(score, budget_used=budget)
                except _CHAT_ERRORS:
                    score = make_unsupported_score(
                        seg, scorer=self.scorer, model_id=self.model_id,
                        budget_used={"segments": 1,
                                     "tokens": self.tokens_per_segment},
                        detail="malformed_score_record")
                results.append(score)
                continue
            results.append(score_from_raw(
                seg, raw, scorer=self.scorer, model_id=self.model_id,
                default_tokens=self.tokens_per_segment))
        return results


__all__ = [
    "FakeVerifierProvider",
    "LABEL_APPROVE",
    "LABEL_DISAPPROVE",
    "LABEL_UNSUPPORTED",
    "LABELS",
    "LABEL_KEYS",
    "LABEL_TO_KEY",
    "ParsedScorerOutput",
    "PromptedVerifierProvider",
    "build_public_context",
    "build_verifier_prompt",
    "parse_provider_output",
    "score_from_raw",
    "segments_from_test",
]
