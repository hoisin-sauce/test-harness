"""Constrained logic-verifier plumbing, budget/cache/aggregation (default off).

Generic, public-only triage layer: scores selected test segments over a fixed
three-label grammar (``APPROVE``/``DISAPPROVE``/``UNSUPPORTED``), aggregates
per-test risk with max/top-k thresholds, and is gated behind an explicit mode.
Default mode ``off`` performs no provider calls and no behaviour changes.

Score record keys (``VerifierScore.to_dict()``): ``segment_id``, ``kind``
(``reasoning_step|assertion|param_row``), ``label``, ``labels``
(``{approve,disapprove,unsupported}`` or ``None``), ``entropy``, ``margin``,
``scorer``, ``model_id``, ``status``
(``scored|label_only|unsupported|error|timeout``), ``calibrated``,
``cache_hit``, ``budget_used`` (``{segments,tokens}``), ``detail``.

``labels``/``entropy``/``margin`` are ``None`` and ``calibrated`` is false when
a provider returns only a label (``label_only``) or cannot produce a valid
distribution. Malformed/unknown/error/timeout outputs become
``unsupported``/``error``/``timeout`` with the ``UNSUPPORTED`` label and never
invent confidence or block. Providers implement
``score_segments(segments, context) -> list[VerifierScore]`` in
``logic_verifier_provider`` (prompted uses only an injected chat/scoring
callable; fake is deterministic). No network/GPU/model call lives here.

Integration hook for orchestration (never wire into deterministic
``public_validator`` defaults)::

    provider = PromptedVerifierProvider(chat_fn=verifier_fn)
    result = verify_tests_public(
        processed_tests, contract=contract, invariants=inv_list,
        provider=provider, config=LogicVerifierConfig.from_env(),
        cache=VerifierCache(), skip_tests=deterministic_blocked_names)
    # warn: result["warnings"] metadata only; escalate: result["escalations"]
    # -> targeted deterministic checks/audit; block: result["blocking"] only
    # when mode=="block" AND calibration_validated=True AND explicit
    # block_threshold is set (otherwise effective mode downgrades to escalate).

``config_from_env``/``LogicVerifierConfig.from_env`` read
``HARNESS_LOGIC_VERIFIER_*`` with mode defaulting to ``off``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from .logic_verifier_safety import (
    MAX_CACHE_ENTRIES, MAX_CONTEXT_CHARS, MAX_RETRIES, MAX_SEGMENT_CHARS,
    MAX_SEGMENTS, MAX_TIMEOUT_S, MAX_TOP_K, MAX_TOKENS_PER_SEGMENT,
    MAX_TOTAL_TOKENS, clamp_float, clamp_int, coerce_token_count,
    empty_aggregation, finite_float, normalize_distribution,
    provider_cache_identity, sanitize_verifier_score, score_record_from_dict,
    valid_block_threshold,
)

LABEL_APPROVE = "APPROVE"
LABEL_DISAPPROVE = "DISAPPROVE"
LABEL_UNSUPPORTED = "UNSUPPORTED"
LABELS = (LABEL_APPROVE, LABEL_DISAPPROVE, LABEL_UNSUPPORTED)
LABEL_KEYS = ("approve", "disapprove", "unsupported")
LABEL_TO_KEY = {LABEL_APPROVE: "approve", LABEL_DISAPPROVE: "disapprove",
                LABEL_UNSUPPORTED: "unsupported"}
KEY_TO_LABEL = {v: k for k, v in LABEL_TO_KEY.items()}

SCORER_VERSION = "logic-verifier-v1"
SCORER_PROMPTED = "prompted:v1"
SCORER_FAKE = "fake:v1"
PROMPT_VERSION = "logic-verifier-prompt-v1"

VALID_MODES = ("off", "warn", "escalate", "block")
VALID_KINDS = ("reasoning_step", "assertion", "param_row")
STATUS_SCORED = "scored"
STATUS_LABEL_ONLY = "label_only"
STATUS_UNSUPPORTED = "unsupported"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"
STATUS_SKIPPED = "skipped"
CACHED_STATUSES = (STATUS_SCORED, STATUS_LABEL_ONLY)
_SCORER_ERRORS = (TimeoutError, OSError, RuntimeError, ValueError, TypeError,
                  KeyError, IndexError, AttributeError, ArithmeticError,
                  MemoryError, RecursionError)


class VerifierLabel(str, Enum):
    """Fixed constrained label grammar shared by all providers."""

    APPROVE = LABEL_APPROVE
    DISAPPROVE = LABEL_DISAPPROVE
    UNSUPPORTED = LABEL_UNSUPPORTED


def parse_label(text: object) -> str | None:
    """Return the exact allowed uppercase label, or ``None`` (strict parse)."""
    if isinstance(text, VerifierLabel):
        return text.value
    if not isinstance(text, str):
        return None
    token = text.strip()
    return token if token in LABELS else None


def canonical_label(label: object) -> str | None:
    """Normalize a label name/key (case-insensitive) to a label."""
    if isinstance(label, VerifierLabel):
        return label.value
    if not isinstance(label, str):
        return None
    token = label.strip()
    if token in LABEL_TO_KEY:
        return token
    return KEY_TO_LABEL.get(token.lower())


def label_key(label: object) -> str | None:
    """Map a label name/key (case-insensitive) to its score-dict key."""
    canonical = canonical_label(label)
    return LABEL_TO_KEY.get(canonical) if canonical else None


def validate_probabilities(labels: object) -> bool:
    """True iff ``labels`` has exactly the three keys summing to 1."""
    if not isinstance(labels, Mapping) or set(labels.keys()) != set(LABEL_KEYS):
        return False
    total = 0.0
    for key in LABEL_KEYS:
        value = labels.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        num = finite_float(value)
        if num is None or num < 0.0:
            return False
        total += num
    return math.isfinite(total) and abs(total - 1.0) <= 1e-6


def _coerce_distribution(labels: object) -> dict[str, float] | None:
    if not isinstance(labels, Mapping):
        return None
    values: dict[str, float] = {}
    for key, value in labels.items():
        key_name = label_key(key)
        if key_name is None or key_name in values:
            continue
        num = finite_float(value)
        if num is None or num < 0.0:
            return None
        values[key_name] = num
    if set(values.keys()) != set(LABEL_KEYS):
        return None
    return normalize_distribution(values, LABEL_KEYS)


def _scale_probability(value: object, log_scale: bool) -> float | None:
    num = finite_float(value)
    if num is None:
        return None
    if log_scale:
        if num > 0.0:
            return None
        num = math.exp(num)
    elif num < 0.0:
        return None
    return num if math.isfinite(num) else None


def normalize_probabilities(raw: object, *, log_scale: bool = False
                            ) -> dict[str, float] | None:
    """Validate/normalize probabilities over the three allowed labels only.

    Extra labels/tokens are ignored; all three allowed labels must be present
    with finite non-negative weights (or non-positive log-probabilities when
    ``log_scale=True``) and a positive total. Missing/malformed input returns
    ``None`` instead of synthesizing confidence.
    """
    values: dict[str, float] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            key_name = label_key(key)
            if key_name is None or key_name in values:
                continue
            num = _scale_probability(value, log_scale)
            if num is None:
                return None
            values[key_name] = num
        if set(values.keys()) != set(LABEL_KEYS):
            return None
    elif isinstance(raw, (list, tuple)) and len(raw) == len(LABEL_KEYS):
        for key_name, value in zip(LABEL_KEYS, raw):
            num = _scale_probability(value, log_scale)
            if num is None:
                return None
            values[key_name] = num
    else:
        return None
    return normalize_distribution(values, LABEL_KEYS)


def compute_entropy(labels: object) -> float | None:
    """Shannon entropy (base 2) of a label distribution, or ``None``."""
    probs = _coerce_distribution(labels)
    if probs is None:
        return None
    return -math.fsum(p * math.log2(p) for p in probs.values() if p > 0.0)


def compute_margin(labels: object) -> float | None:
    """Top-label minus runner-up probability, or ``None`` if invalid."""
    probs = _coerce_distribution(labels)
    if probs is None:
        return None
    ordered = sorted(probs.values(), reverse=True)
    return ordered[0] - ordered[1]


def top_label(labels: object) -> str | None:
    """Return the highest-probability label, or ``None`` if invalid."""
    probs = _coerce_distribution(labels)
    if probs is None:
        return None
    return KEY_TO_LABEL[max(LABEL_KEYS, key=lambda key: probs[key])]


def score_metrics(labels: object) -> dict | None:
    """Return ``{"label", "entropy", "margin"}`` for a distribution."""
    probs = _coerce_distribution(labels)
    if probs is None:
        return None
    entropy = -math.fsum(p * math.log2(p) for p in probs.values() if p > 0.0)
    ordered = sorted(probs.values(), reverse=True)
    best = KEY_TO_LABEL[max(LABEL_KEYS, key=lambda key: probs[key])]
    return {"label": best, "entropy": entropy, "margin": ordered[0] - ordered[1]}


@dataclass(frozen=True)
class VerifierScore:
    """Serializable per-segment verifier score record."""

    segment_id: str
    kind: str = "reasoning_step"
    label: str = LABEL_UNSUPPORTED
    labels: dict[str, float] | None = None
    entropy: float | None = None
    margin: float | None = None
    scorer: str = SCORER_VERSION
    model_id: str = ""
    status: str = STATUS_UNSUPPORTED
    cache_hit: bool = False
    budget_used: dict[str, int] = field(default_factory=dict)
    detail: str = ""

    @property
    def calibrated(self) -> bool:
        if self.status != STATUS_SCORED or not validate_probabilities(self.labels):
            return False
        return self.label == top_label(self.labels)

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id, "kind": self.kind,
            "label": self.label,
            "labels": dict(self.labels) if self.labels is not None else None,
            "entropy": self.entropy, "margin": self.margin,
            "scorer": self.scorer, "model_id": self.model_id,
            "status": self.status, "calibrated": self.calibrated,
            "cache_hit": bool(self.cache_hit),
            "budget_used": dict(self.budget_used), "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "VerifierScore":
        """Reconstruct and revalidate a score record (used for cache entries)."""
        return score_record_from_dict(data)


def normalize_segment(segment: object, *, index: int = 0) -> dict:
    """Normalize a segment string/dict to a stable dict representation."""
    if isinstance(segment, str):
        return {"segment_id": f"segment-{index}", "kind": "reasoning_step",
                "text": segment}
    if isinstance(segment, Mapping):
        out = dict(segment)
        text = out.get("text")
        if text is None:
            text = out.get("content", "")
        segment_id = out.get("segment_id") or out.get("id") or f"segment-{index}"
        out["segment_id"] = str(segment_id)
        out["kind"] = str(out.get("kind") or "reasoning_step")
        out["text"] = "" if text is None else str(text)
        return out
    return {"segment_id": f"segment-{index}", "kind": "reasoning_step",
            "text": "" if segment is None else str(segment)}


def normalize_segments(segments: object) -> list[dict]:
    """Normalize a single segment or an iterable of segments."""
    if segments is None:
        return []
    if isinstance(segments, (str, Mapping)):
        return [normalize_segment(segments, index=0)]
    if isinstance(segments, Sequence):
        return [normalize_segment(item, index=i)
                for i, item in enumerate(segments)]
    return [normalize_segment(segments, index=0)]


def make_scored_score(segment: object, labels: object, *, scorer: str,
                      model_id: str = "", budget_used: Mapping | None = None,
                      cache_hit: bool = False) -> VerifierScore:
    """Build a numeric calibrated score record from probabilities."""
    seg = normalize_segment(segment, index=0)
    probs = normalize_probabilities(labels)
    if probs is None:
        return make_unsupported_score(
            seg, status=STATUS_UNSUPPORTED, scorer=scorer, model_id=model_id,
            budget_used=budget_used, cache_hit=cache_hit,
            detail="invalid_probabilities")
    metrics = score_metrics(probs)
    return VerifierScore(
        segment_id=seg["segment_id"], kind=seg["kind"], label=metrics["label"],
        labels=probs, entropy=metrics["entropy"], margin=metrics["margin"],
        scorer=str(scorer or SCORER_VERSION), model_id=str(model_id or ""),
        status=STATUS_SCORED, cache_hit=bool(cache_hit),
        budget_used=dict(budget_used or {}), detail="")


def make_label_only_score(segment: object, label: object, *, scorer: str,
                          model_id: str = "",
                          budget_used: Mapping | None = None,
                          cache_hit: bool = False, detail: str = ""
                          ) -> VerifierScore:
    """Build a label-only record (no numeric confidence)."""
    seg = normalize_segment(segment, index=0)
    parsed = parse_label(label)
    if parsed is None:
        return make_unsupported_score(
            seg, status=STATUS_UNSUPPORTED, scorer=scorer, model_id=model_id,
            budget_used=budget_used, cache_hit=cache_hit,
            detail=detail or "unknown_label")
    if parsed == LABEL_UNSUPPORTED:
        return make_unsupported_score(
            seg, status=STATUS_UNSUPPORTED, scorer=scorer, model_id=model_id,
            budget_used=budget_used, cache_hit=cache_hit,
            detail=detail or "provider_unsupported")
    return VerifierScore(
        segment_id=seg["segment_id"], kind=seg["kind"], label=parsed,
        labels=None, entropy=None, margin=None,
        scorer=str(scorer or SCORER_VERSION), model_id=str(model_id or ""),
        status=STATUS_LABEL_ONLY, cache_hit=bool(cache_hit),
        budget_used=dict(budget_used or {}),
        detail=detail or "label_only_no_probabilities")


def make_unsupported_score(segment: object, *, status: str = STATUS_UNSUPPORTED,
                           scorer: str = SCORER_VERSION, model_id: str = "",
                           budget_used: Mapping | None = None,
                           cache_hit: bool = False, detail: str = ""
                           ) -> VerifierScore:
    """Build a fail-open record (unsupported/error/timeout/skipped)."""
    seg = normalize_segment(segment, index=0)
    return VerifierScore(
        segment_id=seg["segment_id"], kind=seg["kind"],
        label=LABEL_UNSUPPORTED, labels=None, entropy=None, margin=None,
        scorer=str(scorer or SCORER_VERSION), model_id=str(model_id or ""),
        status=str(status or STATUS_UNSUPPORTED), cache_hit=bool(cache_hit),
        budget_used=dict(budget_used or {}), detail=str(detail or ""))


def _safe_int(value: object, default: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return int(default)
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return int(default)


def _safe_float(value: object, default: float) -> float:
    num = finite_float(value)
    return float(default) if num is None else num


def _safe_threshold(value: object, default: float | None) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    num = finite_float(value)
    if num is None or num < 0.0 or num > 1.0:
        return default
    return num


def _safe_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return bool(default)


@dataclass
class LogicVerifierConfig:
    """Feature-flagged verifier options; default mode is ``off``."""

    mode: str = "off"
    max_segments: int = 8
    max_tokens_per_segment: int = 256
    max_total_tokens: int = 2048
    timeout_s: float = 10.0
    max_retries: int = 0
    max_segment_chars: int = 2000
    context_chars: int = 4000
    top_k: int = 3
    warn_threshold: float = 0.5
    escalate_threshold: float = 0.65
    block_threshold: float | None = None
    calibration_validated: bool = False
    cache_enabled: bool = True
    cache_max_entries: int = 256

    def __post_init__(self) -> None:
        mode = str(self.mode or "off").strip().lower()
        self.mode = mode if mode in VALID_MODES else "off"
        self.max_segments = clamp_int(
            self.max_segments, 8, maximum=MAX_SEGMENTS)
        self.max_tokens_per_segment = clamp_int(
            self.max_tokens_per_segment, 256, minimum=1,
            maximum=MAX_TOKENS_PER_SEGMENT)
        self.max_total_tokens = clamp_int(
            self.max_total_tokens, 2048, maximum=MAX_TOTAL_TOKENS)
        self.timeout_s = clamp_float(
            self.timeout_s, 10.0, minimum=0.0, maximum=MAX_TIMEOUT_S)
        self.max_retries = clamp_int(
            self.max_retries, 0, maximum=MAX_RETRIES)
        self.max_segment_chars = clamp_int(
            self.max_segment_chars, 2000, minimum=50,
            maximum=MAX_SEGMENT_CHARS)
        self.context_chars = clamp_int(
            self.context_chars, 4000, minimum=200,
            maximum=MAX_CONTEXT_CHARS)
        self.top_k = clamp_int(self.top_k, 3, minimum=1, maximum=MAX_TOP_K)
        self.warn_threshold = _safe_threshold(self.warn_threshold, 0.5) or 0.0
        self.escalate_threshold = (
            _safe_threshold(self.escalate_threshold, 0.65) or 0.0)
        self.block_threshold = _safe_threshold(self.block_threshold, None)
        self.calibration_validated = _safe_bool(
            self.calibration_validated, False)
        self.cache_enabled = _safe_bool(self.cache_enabled, True)
        self.cache_max_entries = clamp_int(
            self.cache_max_entries, 256, minimum=1,
            maximum=MAX_CACHE_ENTRIES)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None
                 ) -> "LogicVerifierConfig":
        return config_from_env(env)


def config_from_env(env: Mapping[str, str] | None = None
                    ) -> LogicVerifierConfig:
    """Build config from ``HARNESS_LOGIC_VERIFIER_*`` env values (off default)."""
    src = os.environ if env is None else env

    def get(name: str, default: str = "") -> str:
        value = src.get(name)
        return default if value is None else str(value)

    def get_int(name: str, default: int, minimum: int = 0) -> int:
        return _safe_int(get(name, str(default)), default, minimum=minimum)

    def get_thr(name: str, default: float) -> float:
        return _safe_threshold(get(name, str(default)), default) or 0.0

    mode = get("HARNESS_LOGIC_VERIFIER_MODE", "off").strip().lower()
    if mode not in VALID_MODES:
        mode = "off"
    block_raw = get("HARNESS_LOGIC_VERIFIER_BLOCK_THRESHOLD", "").strip()
    return LogicVerifierConfig(
        mode=mode,
        max_segments=get_int("HARNESS_LOGIC_VERIFIER_MAX_SEGMENTS", 8),
        max_tokens_per_segment=get_int(
            "HARNESS_LOGIC_VERIFIER_MAX_TOKENS_PER_SEGMENT", 256, 1),
        max_total_tokens=get_int(
            "HARNESS_LOGIC_VERIFIER_MAX_TOTAL_TOKENS", 2048),
        timeout_s=max(0.0, _safe_float(
            get("HARNESS_LOGIC_VERIFIER_TIMEOUT_S", "10"), 10.0)),
        max_retries=get_int("HARNESS_LOGIC_VERIFIER_MAX_RETRIES", 0),
        max_segment_chars=get_int(
            "HARNESS_LOGIC_VERIFIER_MAX_SEGMENT_CHARS", 2000, 50),
        context_chars=get_int(
            "HARNESS_LOGIC_VERIFIER_CONTEXT_CHARS", 4000, 200),
        top_k=get_int("HARNESS_LOGIC_VERIFIER_TOP_K", 3, 1),
        warn_threshold=get_thr("HARNESS_LOGIC_VERIFIER_WARN_THRESHOLD", 0.5),
        escalate_threshold=get_thr(
            "HARNESS_LOGIC_VERIFIER_ESCALATE_THRESHOLD", 0.65),
        block_threshold=(_safe_threshold(block_raw, None) if block_raw else None),
        calibration_validated=_safe_bool(
            get("HARNESS_LOGIC_VERIFIER_CALIBRATION_VALIDATED", "0"), False),
        cache_enabled=_safe_bool(get("HARNESS_LOGIC_VERIFIER_CACHE", "1"), True),
        cache_max_entries=get_int(
            "HARNESS_LOGIC_VERIFIER_CACHE_MAX_ENTRIES", 256, 1),
    )


def effective_mode(config: LogicVerifierConfig) -> tuple[str, list[str]]:
    """Resolve effective mode; block requires calibration and a threshold."""
    mode = config.mode if config.mode in VALID_MODES else "off"
    notes: list[str] = []
    if mode != "block":
        return mode, notes
    if not config.calibration_validated:
        notes.append("block_requires_calibration")
        return "escalate", notes
    if config.block_threshold is None:
        notes.append("block_requires_explicit_threshold")
        return "escalate", notes
    if not valid_block_threshold(config.block_threshold):
        notes.append("block_threshold_invalid")
        return "escalate", notes
    return "block", notes


def is_enabled(config: LogicVerifierConfig | None = None) -> bool:
    cfg = (config if isinstance(config, LogicVerifierConfig)
           else LogicVerifierConfig())
    mode, _ = effective_mode(cfg)
    return mode != "off"


def cache_key(*, scorer: str, model_id: str, prompt_version: str,
              prompt_text: str, segment_id: str, segment_text: str,
              provider_identity: str = "") -> str:
    """Stable key over provider/scorer/model version, prompt, and segment."""
    payload = [str(provider_identity or ""), str(scorer or ""),
               str(model_id or ""), str(prompt_version or ""),
               str(prompt_text or ""), str(segment_id or ""),
               str(segment_text or "")]
    blob = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class VerifierCache:
    """Small bounded in-memory score cache keyed by cache_key()."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> VerifierScore | None:
        record = self._entries.get(key)
        if record is None:
            self.misses += 1
            return None
        self.hits += 1
        return VerifierScore.from_dict(record)

    def put(self, key: str, score: VerifierScore | Mapping) -> None:
        record = (score.to_dict() if isinstance(score, VerifierScore)
                  else dict(score))
        if key in self._entries:
            self._entries.pop(key)
        self._entries[key] = record
        while len(self._entries) > self.max_entries:
            self._entries.pop(next(iter(self._entries)))

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def estimate_tokens(text: object) -> int:
    """Deterministic rough token estimate (4 chars/token, rounded up)."""
    value = str(text or "")
    return max(1, (len(value) + 3) // 4) if value else 0


def _score_mapping(score: object) -> dict:
    if isinstance(score, VerifierScore):
        return score.to_dict()
    return dict(score) if isinstance(score, Mapping) else {}


def aggregate_scores(scores: object, *, top_k: int = 3,
                     warn_threshold: float = 0.5,
                     escalate_threshold: float = 0.65,
                     block_threshold: float | None = None) -> dict:
    """Aggregate per-segment scores by max/top-k risk (never multiplication)."""
    k = max(1, int(top_k))
    numeric: list[dict] = []
    label_only: list[dict] = []
    status_counts: dict[str, int] = {}
    items = scores if isinstance(scores, (list, tuple)) else (
        [] if scores is None else [scores])
    for raw in items:
        record = _score_mapping(raw)
        if not record:
            continue
        status = str(record.get("status") or "")
        if status:
            status_counts[status] = status_counts.get(status, 0) + 1
        labels = record.get("labels")
        probs = (normalize_probabilities(labels)
                 if isinstance(labels, Mapping) else None)
        segment_id = str(record.get("segment_id") or "")
        kind = str(record.get("kind") or "reasoning_step")
        if status == STATUS_SCORED and probs is not None:
            numeric.append({
                "segment_id": segment_id, "kind": kind,
                "risk": probs["disapprove"],
                "label": record.get("label") or top_label(probs),
                "status": status})
        elif status == STATUS_LABEL_ONLY and record.get("label") == LABEL_DISAPPROVE:
            label_only.append({
                "segment_id": segment_id, "kind": kind, "risk": None,
                "label": LABEL_DISAPPROVE, "status": status})
    numeric.sort(key=lambda item: (-item["risk"], item["segment_id"]))
    risks = [item["risk"] for item in numeric]
    top_entries = numeric[:k]
    warn_flags = [item for item in numeric if item["risk"] >= warn_threshold]
    warn_flags.extend(label_only)
    escalate_flags = [
        item for item in numeric if item["risk"] >= escalate_threshold]
    block_flags = ([] if not valid_block_threshold(block_threshold) else [
        item for item in numeric if item["risk"] >= block_threshold])
    max_disapprove = max(risks) if risks else 0.0
    top_k_mean = (sum(item["risk"] for item in top_entries)
                  / len(top_entries)) if top_entries else 0.0
    return {
        "max_disapprove": max_disapprove, "max_risk": max_disapprove,
        "top_k": k, "top_k_disapprove": [item["risk"] for item in top_entries],
        "top_k_mean_disapprove": top_k_mean, "numeric_count": len(numeric),
        "label_only_disapprove_count": len(label_only),
        "label_only_disapprove": label_only, "warn_flags": warn_flags,
        "escalate_flags": escalate_flags, "block_flags": block_flags,
        "status_counts": status_counts,
        "unsupported_count": status_counts.get(STATUS_UNSUPPORTED, 0),
        "error_count": status_counts.get(STATUS_ERROR, 0),
        "timeout_count": status_counts.get(STATUS_TIMEOUT, 0),
        "skipped_count": status_counts.get(STATUS_SKIPPED, 0),
    }


def _issue(test_name: str, rule: str, message: str,
           entry: Mapping | None = None) -> dict:
    issue = {"test": test_name, "rule": rule, "message": message}
    if entry:
        for key in ("segment_id", "risk", "status", "label"):
            issue[key] = entry.get(key)
    return issue


def _flag_message(entry: Mapping, prefix: str) -> str:
    risk = entry.get("risk")
    if isinstance(risk, (int, float)):
        return f"{prefix} segment {entry.get('segment_id')} (risk={risk:.3f})"
    return (f"{prefix} segment {entry.get('segment_id')} "
            f"(label-only {entry.get('label')})")


def _score_tokens(score: VerifierScore) -> int:
    value = score.budget_used.get("tokens")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    num = finite_float(value)
    return max(0, int(num)) if num is not None else 0


def _ensure_budget(score: VerifierScore, segment: Mapping, *, scorer: str,
                   model_id: str) -> VerifierScore:
    budget = dict(score.budget_used)
    if "segments" not in budget:
        budget["segments"] = 1
    if "tokens" not in budget:
        budget["tokens"] = estimate_tokens(segment.get("text"))
    if score.scorer == scorer and score.model_id == model_id:
        return score if budget == score.budget_used else replace(
            score, budget_used=budget)
    return replace(score, scorer=scorer or score.scorer,
                   model_id=model_id or score.model_id, budget_used=budget)


def _coerce_one_score(item: object, segment: Mapping, *, scorer: str,
                      model_id: str) -> VerifierScore:
    if isinstance(item, VerifierScore) or (
            isinstance(item, Mapping) and "status" in item and (
            "label" in item or "labels" in item)):
        try:
            return sanitize_verifier_score(
                item, segment=segment, scorer=scorer, model_id=model_id)
        except _SCORER_ERRORS:
            return make_unsupported_score(
                segment, scorer=scorer, model_id=model_id,
                detail="malformed_score_record")
    from . import logic_verifier_provider as provider_mod
    return provider_mod.score_from_raw(
        segment, item, scorer=scorer, model_id=model_id)


def _coerce_provider_scores(raw_scores: object, segment: Mapping, *,
                            scorer: str, model_id: str) -> VerifierScore:
    if isinstance(raw_scores, (VerifierScore, Mapping, str)) or raw_scores is None:
        items = [raw_scores]
    elif isinstance(raw_scores, (list, tuple)):
        items = list(raw_scores)
    else:
        return make_unsupported_score(
            segment, scorer=scorer, model_id=model_id,
            detail="malformed_provider_result")
    if not items:
        return make_unsupported_score(
            segment, scorer=scorer, model_id=model_id,
            detail="empty_provider_result")
    if len(items) != 1:
        return make_unsupported_score(
            segment, scorer=scorer, model_id=model_id,
            detail="provider_result_count_mismatch")
    score = _coerce_one_score(items[0], segment, scorer=scorer,
                              model_id=model_id)
    return _ensure_budget(score, segment, scorer=scorer, model_id=model_id)


def _prompt_fingerprint(provider: object, segment: Mapping,
                        context: Mapping) -> str:
    fn = getattr(provider, "prompt_text", None)
    if not callable(fn):
        fn = getattr(provider, "build_prompt", None)
    material: object = None
    if callable(fn):
        try:
            material = fn(segment, context)
        except _SCORER_ERRORS:
            material = ""
    if material is None:
        material = {key: context.get(key) for key in sorted(context)}
    if isinstance(material, (Mapping, list, tuple)):
        try:
            return json.dumps(material, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return str(material)
    return str(material)


def verify_test_segments(test_name: str, segments: object,
                         context: Mapping | None = None, *,
                         provider: object = None,
                         config: LogicVerifierConfig | None = None,
                         cache: VerifierCache | None = None,
                         clock: Callable[[], float] | None = None) -> dict:
    """Score bounded segments for one test and apply mode/threshold policy.

    Default config mode ``off`` returns ``enabled=False`` without calling
    ``provider``, cache, or clock. Provider errors/timeouts/unknown output
    degrade to fail-open ``UNSUPPORTED`` records and never block. Timeout is
    checked post-hoc after a provider callable returns (no safe interrupt).
    """
    cfg = (config if isinstance(config, LogicVerifierConfig)
           else LogicVerifierConfig())
    requested = cfg.mode
    mode, notes = effective_mode(cfg)
    test = str(test_name or "test")
    empty_agg = empty_aggregation(cfg.top_k)
    result: dict[str, Any] = {
        "test": test, "requested_mode": requested, "mode": mode,
        "enabled": mode != "off", "action": "none", "blocking": [],
        "warnings": [], "escalations": [], "scores": [],
        "aggregation": empty_agg,
        "budget_used": {"segments": 0, "tokens": 0, "segments_attempted": 0,
                        "cache_hits": 0, "provider_calls": 0},
        "skipped": [], "notes": list(notes),
    }
    if mode == "off":
        return result
    if provider is None:
        result["notes"].append("no_provider")
        return result
    all_segments = normalize_segments(segments)
    selected = all_segments[:cfg.max_segments]
    for extra in all_segments[cfg.max_segments:]:
        result["skipped"].append({
            "segment_id": extra.get("segment_id"),
            "reason": "max_segments_budget"})
    scorer = str(getattr(provider, "scorer", "") or SCORER_VERSION)
    model_id = str(getattr(provider, "model_id", "") or "")
    prompt_version = str(getattr(provider, "version", "") or PROMPT_VERSION)
    provider_identity = provider_cache_identity(provider)
    base_ctx = dict(context) if isinstance(context, Mapping) else {}
    clock_fn = clock or time.monotonic
    active_cache = cache
    if active_cache is None and cfg.cache_enabled:
        active_cache = VerifierCache(cfg.cache_max_entries)
    used_segments = 0
    used_tokens = 0
    provider_calls = 0
    cache_hits = 0
    scores: list[VerifierScore] = []
    for segment in selected:
        if used_tokens >= cfg.max_total_tokens:
            result["skipped"].append({
                "segment_id": segment.get("segment_id"),
                "reason": "token_budget"})
            continue
        prompt_fp = (_prompt_fingerprint(provider, segment, base_ctx)
                     if cfg.cache_enabled else "")
        key = cache_key(
            scorer=scorer, model_id=model_id, prompt_version=prompt_version,
            prompt_text=prompt_fp, segment_id=str(segment.get("segment_id")),
            segment_text=str(segment.get("text")),
            provider_identity=provider_identity)
        cached = (active_cache.get(key)
                  if cfg.cache_enabled and active_cache is not None else None)
        if cached is not None:
            scores.append(replace(
                cached, cache_hit=True,
                budget_used={"segments": 0, "tokens": 0}))
            used_segments += 1
            cache_hits += 1
            continue
        attempts = max(0, cfg.max_retries) + 1
        score: VerifierScore | None = None
        attempt_tokens_total = 0
        for attempt in range(attempts):
            remaining = max(
                1, cfg.max_total_tokens - used_tokens - attempt_tokens_total)
            call_ctx = dict(base_ctx)
            call_ctx["max_tokens"] = max(
                1, min(cfg.max_tokens_per_segment, remaining))
            provider_calls += 1
            start = float(clock_fn())
            raw_scores: object = None
            try:
                raw_scores = provider.score_segments([segment], call_ctx)
            except TimeoutError as exc:
                score = make_unsupported_score(
                    segment, status=STATUS_TIMEOUT, scorer=scorer,
                    model_id=model_id, detail=str(exc)[:200] or "timeout")
            except _SCORER_ERRORS as exc:
                score = make_unsupported_score(
                    segment, status=STATUS_ERROR, scorer=scorer,
                    model_id=model_id,
                    detail=f"{type(exc).__name__}: {exc}"[:200])
            elapsed = max(0.0, float(clock_fn()) - start)
            if raw_scores is not None:
                try:
                    score = _coerce_provider_scores(
                        raw_scores, segment, scorer=scorer,
                        model_id=model_id)
                except (_SCORER_ERRORS + (MemoryError, RecursionError)):
                    score = make_unsupported_score(
                        segment, status=STATUS_ERROR, scorer=scorer,
                        model_id=model_id, detail="provider_result_error")
            if elapsed > cfg.timeout_s:
                score = make_unsupported_score(
                    segment, status=STATUS_TIMEOUT, scorer=scorer,
                    model_id=model_id,
                    detail=f"timeout_after_{elapsed:.3f}s")
            attempt_tokens = _score_tokens(score) if score is not None else 0
            if (score is not None and score.status in (
                    STATUS_TIMEOUT, STATUS_ERROR) and attempt_tokens <= 0):
                attempt_tokens = max(1, estimate_tokens(segment.get("text")))
            attempt_tokens = coerce_token_count(
                attempt_tokens, maximum=cfg.max_tokens_per_segment)
            attempt_tokens_total += attempt_tokens
            if score is not None:
                if _score_tokens(score) != attempt_tokens_total:
                    budget = dict(score.budget_used)
                    budget["tokens"] = attempt_tokens_total
                    score = replace(score, budget_used=budget)
            if (score is not None and score.status in (STATUS_TIMEOUT,
                                                       STATUS_ERROR)
                    and attempt + 1 < attempts
                    and used_tokens + attempt_tokens_total
                    < cfg.max_total_tokens):
                continue
            break
        if score is None:
            score = make_unsupported_score(
                segment, scorer=scorer, model_id=model_id,
                detail="missing_provider_score")
        scores.append(score)
        used_segments += 1
        used_tokens += _score_tokens(score)
        if (cfg.cache_enabled and active_cache is not None
                and score.status in CACHED_STATUSES and not score.cache_hit):
            active_cache.put(key, score)
    score_dicts = [score.to_dict() for score in scores]
    try:
        aggregation = aggregate_scores(
            score_dicts, top_k=cfg.top_k, warn_threshold=cfg.warn_threshold,
            escalate_threshold=cfg.escalate_threshold,
            block_threshold=(cfg.block_threshold if mode == "block" else None))
    except (_SCORER_ERRORS + (MemoryError, RecursionError)):
        result["notes"].append("aggregation_error")
        aggregation = empty_agg
    warnings = [
        _issue(test, "logic_verifier_warn",
               _flag_message(entry, "logic verifier flagged"), entry)
        for entry in aggregation["warn_flags"]
    ]
    escalations = [
        _issue(test, "logic_verifier_escalate",
               _flag_message(entry, "logic verifier escalation"), entry)
        for entry in aggregation["escalate_flags"]
    ] if mode in ("escalate", "block") else []
    blocking = [
        _issue(test, "logic_verifier_block",
               _flag_message(entry, "logic verifier block"), entry)
        for entry in aggregation["block_flags"]
    ] if mode == "block" else []
    action = ("block" if blocking else "escalate" if escalations
              else "warn" if warnings else "none")
    result.update({
        "action": action, "warnings": warnings, "escalations": escalations,
        "blocking": blocking, "scores": score_dicts,
        "aggregation": aggregation,
        "budget_used": {
            "segments": used_segments, "tokens": used_tokens,
            "segments_attempted": len(selected), "cache_hits": cache_hits,
            "provider_calls": provider_calls},
    })
    return result


def verify_tests_public(tests: object, *, contract: object = None,
                        invariants: object = None, provider: object = None,
                        config: LogicVerifierConfig | None = None,
                        cache: VerifierCache | None = None,
                        clock: Callable[[], float] | None = None,
                        skip_tests: object = None,
                        max_tests: int | None = None) -> dict:
    """Optional orchestration hook; no-op unless config mode is enabled.

    Returns ``{ok, enabled, mode, requested_mode, results, warnings,
    escalations, blocking, notes}``. ``ok`` is false only when block mode is
    calibrated and a segment crosses the explicit block threshold; scorer
    failures/timeouts/malformed outputs never contribute blocking issues.
    """
    cfg = (config if isinstance(config, LogicVerifierConfig)
           else LogicVerifierConfig())
    requested = cfg.mode
    mode, notes = effective_mode(cfg)
    out: dict[str, Any] = {
        "ok": True, "enabled": mode != "off", "mode": mode,
        "requested_mode": requested, "results": [], "warnings": [],
        "escalations": [], "blocking": [], "notes": list(notes),
    }
    if mode == "off":
        return out
    if provider is None:
        out["notes"].append("no_provider")
        return out
    from . import logic_verifier_provider as provider_mod
    skip_names = {str(name) for name in (skip_tests or [])}
    raw_tests = [test for test in (tests or []) if isinstance(test, Mapping)]
    if max_tests is not None:
        raw_tests = raw_tests[:max(0, int(max_tests))]
    shared_cache = cache
    if shared_cache is None and cfg.cache_enabled:
        shared_cache = VerifierCache(cfg.cache_max_entries)
    for test in raw_tests:
        name = str(test.get("name") or "test")
        if name in skip_names:
            out["notes"].append(f"skipped_test:{name}")
            continue
        segments = provider_mod.segments_from_test(
            test, max_segments=cfg.max_segments,
            max_chars=cfg.max_segment_chars)
        if not segments:
            out["notes"].append(f"no_segments:{name}")
            continue
        context = provider_mod.build_public_context(
            contract, invariants, test, context_chars=cfg.context_chars)
        result = verify_test_segments(
            name, segments, context, provider=provider, config=cfg,
            cache=shared_cache, clock=clock)
        out["results"].append(result)
        out["warnings"].extend(result["warnings"])
        out["escalations"].extend(result["escalations"])
        out["blocking"].extend(result["blocking"])
    out["ok"] = not out["blocking"]
    return out
