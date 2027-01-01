"""Generic contract repair derived from visible test expectations.

Refactored package (docs/plans/HARNESS_REFACTOR_PLAN.md Phase 3): concern submodules plus
a metadata registry, while this __init__ preserves the legacy
``contract_repair`` public API used across the harness.
"""
from __future__ import annotations

from .api_contracts import fix_visible_contract
from .retry import fix_counter_recording
from .storage import fix_reused_cursor_fetch
from .names import (
    fix_annotated_object_attribute_typos,
    fix_function_local_undefined_references,
    fix_method_keyword_argument_names,
    fix_missing_method_call_names,
    fix_self_attribute_and_row_key_typos,
    fix_unknown_self_mapping_attribute,
)
from .containers import (
    fix_container_membership_branch_key,
    fix_identity_comprehension_flattening,
    fix_index_helper_record_sync,
    fix_loop_guard_iterable_bug,
    fix_object_container_delegation,
    fix_return_accumulator_typo,
    fix_tuple_dataclass_replace_fields,
)
from .patterns import (
    fix_nonpositive_id_validation,
    fix_prefix_rewrite_missing_separator,
    fix_prefix_rewrite_uses_old_prefix,
)
from .registry import (
    FIXERS, FixerSpec, aggressive_fixers_enabled, fixer_names, gate_fixers,
    get_fixer, iter_fixers, phase_applied_fixers, run_named_fixers,
)

__all__ = [
    "FIXERS", "FixerSpec", "aggressive_fixers_enabled", "fixer_names",
    "gate_fixers", "get_fixer", "iter_fixers", "phase_applied_fixers",
    "run_named_fixers",
    "fix_visible_contract", "fix_counter_recording",
    "fix_reused_cursor_fetch",
    "fix_self_attribute_and_row_key_typos",
    "fix_unknown_self_mapping_attribute",
    "fix_annotated_object_attribute_typos",
    "fix_method_keyword_argument_names", "fix_missing_method_call_names",
    "fix_function_local_undefined_references",
    "fix_tuple_dataclass_replace_fields",
    "fix_container_membership_branch_key",
    "fix_object_container_delegation", "fix_return_accumulator_typo",
    "fix_identity_comprehension_flattening", "fix_loop_guard_iterable_bug",
    "fix_index_helper_record_sync", "fix_nonpositive_id_validation",
    "fix_prefix_rewrite_uses_old_prefix",
    "fix_prefix_rewrite_missing_separator",
]
