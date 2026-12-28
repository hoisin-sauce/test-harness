"""Named runtime environment profiles for centralized task runs.

Profiles contain only generic harness/server settings. Kernel selection is
separate: callers set ``HARNESS_EXE`` from the resolved kernel provenance.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

PROFILE_NAMES = ("e2e", "bare")

# The established end-to-end profile. Values match the historical runner
# defaults and stay generic: no task ids, repositories or build names.
_E2E_ENV = {
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "8",
    "HARNESS_CTX": "131072",
    "HARNESS_NP": "10",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_REPAIR_PREFETCH": "0",
    "HARNESS_PARALLEL_REPAIR": "0",
    "HARNESS_MUTATION": "0",
    "HARNESS_FAIL_FAST_PHASE": "1",
    "HARNESS_MAX_WALL_S": "1500",
    "HARNESS_WARMUP": "0",
    "GGML_KVC_ATTN": "1",
}

# Historical base_env() cleared these before applying profile defaults.
_LEGACY_CLEAR_KEYS = (
    "HARNESS_MODEL",
    "HARNESS_PLE",
    "HARNESS_MODEL_POLICY",
    "HARNESS_CTX",
    "HARNESS_NP",
    "HARNESS_DRAFT_N",
    "HARNESS_MTP",
    "HARNESS_REPAIR_PREFETCH",
    "HARNESS_PARALLEL_REPAIR",
    "HARNESS_ERROR_ORIGIN_TURN",
)

AMBIENT_STRIP_PREFIXES = ("HARNESS_", "GGML_KVC_")


def profile_env(
    root: str | Path,
    profile: str = "e2e",
    *,
    ambient: Mapping[str, str] | None = None,
    sanitize: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Build a child-process environment for ``profile``.

    With ``sanitize=True``, ambient harness/kernel flags are stripped so a
    shell's stale settings cannot silently change an experiment.  With
    ``sanitize=False``, legacy compatibility behavior is preserved: only the
    historical clear list is removed.
    """
    if profile not in PROFILE_NAMES:
        raise ValueError(
            f"unknown profile {profile!r}; choose one of {', '.join(PROFILE_NAMES)}")
    source = dict(os.environ if ambient is None else ambient)
    stripped: list[str] = []
    if sanitize:
        for key in list(source):
            if key.startswith(AMBIENT_STRIP_PREFIXES):
                stripped.append(key)
                source.pop(key, None)
    else:
        for key in _LEGACY_CLEAR_KEYS:
            source.pop(key, None)
    if profile == "e2e":
        defaults = dict(_E2E_ENV)
        repair_attempts = source.get("HARNESS_REPAIR_ATTEMPTS")
        defaults["HARNESS_REPAIR_ATTEMPTS"] = repair_attempts or "6"
        source.update(defaults)
    return source, sorted(stripped)


def relevant_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return the harness/kernel subset worth recording in a run manifest."""
    return {
        key: str(env[key])
        for key in sorted(env)
        if key.startswith(("HARNESS_", "GGML_"))
    }
