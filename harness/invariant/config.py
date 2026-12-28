"""Shared configuration for the invariant generator package."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

N_PREDICT = 2000
DEFAULT_FANOUT = int(os.environ.get("INVARIANT_FANOUT", "8"))
DEFAULT_TESTS_PER_INVARIANT = int(os.environ.get("INVARIANT_TESTS", "2"))
DEFAULT_MIN_MUTATION_SCORE = float(os.environ.get("INVARIANT_MIN_MUTATION_SCORE", "0.5"))
DEFAULT_MIN_COVERAGE = float(os.environ.get("INVARIANT_MIN_COVERAGE", "0.0"))
COVERAGE_TIMEOUT_S = float(os.environ.get("INVARIANT_COVERAGE_TIMEOUT", "300"))
PYTEST_TIMEOUT_S = float(os.environ.get("INVARIANT_PYTEST_TIMEOUT", "180"))
COPY_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules",
    "*.pyc", "models", "buildchain")
MAX_REPAIR_FAILURES = 4
