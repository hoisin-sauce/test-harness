"""Longscope harness package.

Phase 2 of docs/plans/HARNESS_REFACTOR_PLAN.md: central configuration and explicit run
context for the refactored harness. Existing flat modules under ``tools/``
remain import-compatible facades during the incremental migration.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Compatibility bridge during the migration: the harness package lives at the
# repository root while legacy service modules (workspace_guard, harness_paths,
# contract_repair, ...) still live under tools/ and are imported flat.
_TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from .config import (
    HarnessConfig,
    default_harness_root,
    get_bool,
    get_env,
    get_float,
    get_int,
)
from .context import PhaseContext, RunContext, RunState

__all__ = [
    "HarnessConfig",
    "default_harness_root",
    "get_bool",
    "get_env",
    "get_float",
    "get_int",
    "PhaseContext",
    "RunContext",
    "RunState",
]
