"""Compatibility shim for moved invariant support module.

Implementation: harness.invariant.support.invariant_plan_first
"""
from __future__ import annotations

from harness.invariant.support import invariant_plan_first as _impl

for _name, _val in vars(_impl).items():
    if not _name.startswith("__"):
        globals()[_name] = _val
