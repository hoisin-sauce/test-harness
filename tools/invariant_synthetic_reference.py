"""Compatibility shim for moved invariant support module.

Implementation: harness.invariant.support.invariant_synthetic_reference
"""
from __future__ import annotations

from harness.invariant.support import invariant_synthetic_reference as _impl

for _name, _val in vars(_impl).items():
    if not _name.startswith("__"):
        globals()[_name] = _val
