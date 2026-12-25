"""Shared helpers and constants for contract repair fixers."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


SKIP_DIRS = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
             "tests", ".hypothesis", "cache", "node_modules"}

def _is_str_const(n) -> bool:
    return isinstance(n, ast.Constant) and isinstance(n.value, str)
