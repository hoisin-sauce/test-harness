"""Overflow-safe numeric, config-clamp, and score-sanitization helpers.

These helpers are shared by ``logic_verifier`` and the provider adapters so
provider-supplied records and extreme numeric payloads are validated in one
place.  ``logic_verifier`` is imported lazily inside score helpers to avoid a
circular module import.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

MAX_OUTPUT_NESTING = 8
MAX_BUDGET_ITEMS = 16
MAX_BUDGET_VALUE = 1_000_000_000

MAX_SEGMENTS = 64
MAX_TOKENS_PER_SEGMENT = 4096
MAX_TOTAL_TOKENS = 32768
MAX_TIMEOUT_S = 300.0
MAX_RETRIES = 5
MAX_SEGMENT_CHARS = 20000
MAX_CONTEXT_CHARS = 20000
MAX_TOP_K = 32
MAX_CACHE_ENTRIES = 2048

_SCORE_FIELDS = (
    "segment_id", "kind", "label", "labels", "entropy", "margin", "scorer",
    "model_id", "status", "cache_hit", "budget_used", "detail",
)


def finite_float(value: object) -> float | None:
    """Return a finite float, rejecting bools, NaN, infinities, overflow."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def clamp_int(value: object, default: int, *, minimum: int = 0,
              maximum: int | None = None) -> int:
    """Coerce to int, apply bounds, and fall back safely on bad values."""
    if isinstance(value, bool):
        num = int(default)
    else:
        try:
            num = int(value)
        except (TypeError, ValueError, OverflowError):
            num = int(default)
    num = max(minimum, num)
    if maximum is not None:
        num = min(num, int(maximum))
    return num


def clamp_float(value: object, default: float, *, minimum: float = 0.0,
                maximum: float | None = None) -> float:
    """Coerce to finite float with bounds, falling back on bad values."""
    num = finite_float(value)
    if num is None:
        num = float(default)
    num = max(float(minimum), num)
    if maximum is not None:
        num = min(num, float(maximum))
    return num


def normalize_distribution(values: Mapping[str, float],
                           keys: Sequence[str]) -> dict[str, float] | None:
    """Normalize non-negative finite weights without overflow.

    Weights are pre-scaled by their maximum before summation so finite huge
    values cannot overflow ``math.fsum``.
    """
    if not isinstance(values, Mapping) or set(values.keys()) != set(keys):
        return None
    clean: dict[str, float] = {}
    for key in keys:
        num = finite_float(values.get(key))
        if num is None or num < 0.0:
            return None
        clean[key] = num
    max_value = max(clean.values()) if clean else 0.0
    if not math.isfinite(max_value) or max_value <= 0.0:
        return None
    scaled = {key: clean[key] / max_value for key in keys}
    total = math.fsum(scaled.values())
    if not math.isfinite(total) or total <= 0.0:
        return None
    out = {key: scaled[key] / total for key in keys}
    if any(not math.isfinite(v) or v < 0.0 for v in out.values()):
        return None
    if abs(math.fsum(out.values()) - 1.0) > 1e-6:
        return None
    return out


def valid_block_threshold(value: object) -> bool:
    """True iff ``value`` is a usable positive block threshold in (0, 1]."""
    num = finite_float(value)
    return num is not None and 0.0 < num <= 1.0


def coerce_token_count(value: object, *, default: int = 0,
                       maximum: int = MAX_TOKENS_PER_SEGMENT) -> int:
    """Clamp a provider/caller token count to a bounded non-negative int."""
    cap = max(0, int(maximum))
    fallback = clamp_int(default, 0, minimum=0, maximum=cap)
    return clamp_int(value, fallback, minimum=0, maximum=cap)


def _callable_identity(fn: object) -> str:
    owner = getattr(fn, "__self__", None)
    base = getattr(fn, "__func__", fn)
    module = getattr(base, "__module__", "") or type(base).__module__
    qualname = getattr(base, "__qualname__", "") or type(base).__qualname__
    owner_part = id(owner) if owner is not None else id(base)
    return f"callable:{module}.{qualname}:{owner_part}:{id(base)}"


def provider_cache_identity(provider: object) -> str:
    """Resolve provider cache namespace from explicit or object identity."""
    for attr in ("cache_identity", "cache_namespace"):
        value = getattr(provider, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    chat_fn = getattr(provider, "chat_fn", None)
    if callable(chat_fn):
        return _callable_identity(chat_fn)
    cls = type(provider)
    return f"{cls.__module__}.{cls.__qualname__}:{id(provider)}"


def empty_aggregation(top_k: int = 3) -> dict:
    """Return the zero/empty aggregation shape without running aggregation."""
    return {
        "max_disapprove": 0.0, "max_risk": 0.0, "top_k": int(top_k),
        "top_k_disapprove": [], "top_k_mean_disapprove": 0.0,
        "numeric_count": 0, "label_only_disapprove_count": 0,
        "label_only_disapprove": [], "warn_flags": [],
        "escalate_flags": [], "block_flags": [], "status_counts": {},
        "unsupported_count": 0, "error_count": 0, "timeout_count": 0,
        "skipped_count": 0,
    }


def coerce_budget(raw: object) -> dict[str, int]:
    """Defensively coerce a provider/cached budget mapping to bounded ints."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    count = 0
    for key, value in raw.items():
        if count >= MAX_BUDGET_ITEMS:
            break
        count += 1
        if isinstance(value, bool):
            continue
        num = finite_float(value)
        if num is None or num < 0.0:
            continue
        out[str(key)[:64]] = min(int(num), MAX_BUDGET_VALUE)
    return out


def _normalized_labels(lv_mod: object, raw_labels: object) -> dict | None:
    if not isinstance(raw_labels, Mapping):
        return None
    if lv_mod.validate_probabilities(raw_labels):
        return {key: float(raw_labels[key]) for key in lv_mod.LABEL_KEYS}
    return lv_mod.normalize_probabilities(raw_labels)


def score_from_fields(data: Mapping, *, segment: object = None,
                      scorer: str | None = None,
                      model_id: str | None = None):
    """Build a validated ``VerifierScore`` from untrusted record fields."""
    from . import logic_verifier as lv

    if not isinstance(data, Mapping):
        raise ValueError("score record must be a mapping")
    if segment is not None:
        seg = lv.normalize_segment(segment, index=0)
        segment_id, kind = seg["segment_id"], seg["kind"]
    else:
        segment_id = str(data.get("segment_id") or "")[:500]
        raw_kind = str(data.get("kind") or "reasoning_step")
        kind = raw_kind if raw_kind in lv.VALID_KINDS else "reasoning_step"

    raw_labels = data.get("labels")
    labels = _normalized_labels(lv, raw_labels)
    bad_labels = raw_labels is not None and labels is None
    raw_label = data.get("label")
    raw_status = data.get("status")
    status_text = "" if raw_status is None else str(raw_status).strip().lower()
    if status_text not in (
            lv.STATUS_SCORED, lv.STATUS_LABEL_ONLY, lv.STATUS_UNSUPPORTED,
            lv.STATUS_ERROR, lv.STATUS_TIMEOUT, lv.STATUS_SKIPPED):
        if status_text:
            status_text = lv.STATUS_UNSUPPORTED
        elif bad_labels:
            status_text = lv.STATUS_UNSUPPORTED
        elif labels is not None:
            status_text = lv.STATUS_SCORED
        elif lv.parse_label(raw_label) in (lv.LABEL_APPROVE,
                                          lv.LABEL_DISAPPROVE):
            status_text = lv.STATUS_LABEL_ONLY
        else:
            status_text = lv.STATUS_UNSUPPORTED
    elif bad_labels and status_text in (lv.STATUS_SCORED, lv.STATUS_LABEL_ONLY):
        status_text = lv.STATUS_UNSUPPORTED

    entropy: float | None = None
    margin: float | None = None
    label = lv.LABEL_UNSUPPORTED
    if status_text == lv.STATUS_SCORED:
        if labels is None:
            status_text = lv.STATUS_UNSUPPORTED
        else:
            metrics = lv.score_metrics(labels)
            label = metrics["label"]
            entropy, margin = metrics["entropy"], metrics["margin"]
    elif status_text == lv.STATUS_LABEL_ONLY:
        labels = None
        parsed = lv.parse_label(raw_label)
        if parsed in (lv.LABEL_APPROVE, lv.LABEL_DISAPPROVE):
            label = parsed
        else:
            status_text = lv.STATUS_UNSUPPORTED
    else:
        labels = None

    final_scorer = (str(scorer or lv.SCORER_VERSION)
                    if scorer is not None
                    else str(data.get("scorer") or lv.SCORER_VERSION))
    if model_id is not None:
        final_model = str(model_id)
    else:
        final_model = str(data.get("model_id") or "")
    return lv.VerifierScore(
        segment_id=segment_id, kind=kind, label=label, labels=labels,
        entropy=entropy, margin=margin, scorer=final_scorer[:200],
        model_id=final_model[:200], status=status_text,
        cache_hit=data.get("cache_hit") is True,
        budget_used=coerce_budget(data.get("budget_used")),
        detail=str(data.get("detail") or "")[:500])


def score_record_from_dict(data: object):
    """Strict ``from_dict`` entry point used by cache and provider paths."""
    if not isinstance(data, Mapping):
        raise ValueError("score record must be a mapping")
    return score_from_fields(data)


def sanitize_verifier_score(item: object, *, segment: object = None,
                            scorer: str | None = None,
                            model_id: str | None = None):
    """Sanitize a provider-supplied ``VerifierScore`` or record mapping."""
    if isinstance(item, Mapping):
        data = {name: item.get(name) for name in _SCORE_FIELDS
                if name in item}
    elif all(hasattr(item, name) for name in _SCORE_FIELDS):
        data = {name: getattr(item, name) for name in _SCORE_FIELDS}
    else:
        raise ValueError("not a score record")
    return score_from_fields(data, segment=segment, scorer=scorer,
                             model_id=model_id)
