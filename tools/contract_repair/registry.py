"""Registry metadata for deterministic contract repair fixers.

New fixers should be added to the appropriate concern module and registered
here; callers can enumerate metadata without editing every call site.
Each spec records the exact callable parameter names so a generic dispatcher
can bind a shared repair context.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from . import api_contracts, containers, names, patterns, retry, storage


def aggressive_fixers_enabled(task: dict | None = None) -> bool:
    """Fixture-shaped/broad fixers require explicit aggressive opt-in."""
    task = task or {}
    if task.get("allow_aggressive_fixers"):
        return True
    raw = os.environ.get("HARNESS_AGGRESSIVE_FIXERS", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class FixerSpec:
    id: str
    fn: Callable
    group: str
    params: tuple[str, ...] = ()
    description: str = ""
    metadata: dict = field(default_factory=dict)


def _spec(fn, group, params, description, *, fixer_id: str | None = None,
          **metadata):
    return FixerSpec(id=fixer_id or fn.__name__, fn=fn, group=group,
                     params=tuple(params), description=description,
                     metadata=dict(metadata))


FIXERS: tuple[FixerSpec, ...] = (
    _spec(api_contracts.fix_visible_contract, "api",
          ("fix_text", "task", "on_before_write"),
          "Repair registry/module wiring from visible declarative contract.",
          fixer_id="fix_visible_contract", gate_scope="opt_in",
          risk="aggressive"),
    _spec(retry.fix_counter_recording, "retry",
          ("evidence_text", "on_before_write"),
          "Wire sibling counter recorder calls into retry loops.",
          gate_scope="opt_in", risk="aggressive"),
    _spec(storage.fix_reused_cursor_fetch, "storage",
          ("text", "on_before_write"),
          "Materialise repeated cursor fetchall() results.",
          gate_scope="opt_in", risk="aggressive"),
    _spec(names.fix_self_attribute_and_row_key_typos, "names",
          ("text", "on_before_write"),
          "Repair drifted self attributes and constructor assignments.",
          gate_scope="opt_in", risk="aggressive"),
    _spec(names.fix_unknown_self_mapping_attribute, "names",
          ("evidence_text", "paths", "on_before_write"),
          "Repair unknown self mapping attribute from AttributeError evidence.",
          gate_scope="opt_in", risk="aggressive"),
    _spec(names.fix_annotated_object_attribute_typos, "names",
          ("paths", "on_before_write"),
          "Repair variable attribute typos using class annotations.",
          phase_scope="applied", attempt_key="annotated_attr_fixes",
          log_label="deterministic annotated attr fix"),
    _spec(names.fix_method_keyword_argument_names, "names",
          ("paths", "on_before_write"),
          "Repair wrong keyword argument names for sibling methods.",
          phase_scope="applied", attempt_key="keyword_arg_fixes",
          log_label="deterministic keyword arg fix"),
    _spec(names.fix_missing_method_call_names, "names",
          ("paths", "on_before_write"),
          "Repair calls to missing class methods.",
          phase_scope="applied", attempt_key="method_call_fixes",
          log_label="deterministic method name fix"),
    _spec(names.fix_function_local_undefined_references, "names",
          ("evidence_text", "on_before_write"),
          "Repair undefined names inside function scopes."),
    _spec(containers.fix_tuple_dataclass_replace_fields, "containers",
          ("paths", "on_before_write"),
          "Wrap list/set values for tuple-annotated dataclass fields.",
          phase_scope="applied", attempt_key="tuple_field_fixes",
          log_label="deterministic tuple field fix"),
    _spec(containers.fix_container_membership_branch_key, "containers",
          ("paths", "on_before_write"),
          "Fix emptiness check using removed member instead of mapping key.",
          phase_scope="applied", attempt_key="container_key_fixes",
          log_label="deterministic container key fix"),
    _spec(containers.fix_object_container_delegation, "containers",
          ("paths", "on_before_write"),
          "Delegate mapping operations to a private dict field.",
          phase_scope="applied", attempt_key="container_delegation_fixes",
          log_label="deterministic container delegation fix",
          gate_scope="opt_in", risk="aggressive"),
    _spec(containers.fix_return_accumulator_typo, "containers",
          ("paths", "on_before_write"),
          "Return accumulated list instead of input parameter.",
          phase_scope="applied", attempt_key="return_accumulator_fixes",
          log_label="deterministic return accumulator fix"),
    _spec(containers.fix_identity_comprehension_flattening, "containers",
          ("paths", "on_before_write"),
          "Flatten identity nested comprehension generator.",
          phase_scope="applied", attempt_key="comprehension_fixes",
          log_label="deterministic comprehension flatten"),
    _spec(containers.fix_loop_guard_iterable_bug, "containers",
          ("paths", "on_before_write"),
          "Fix loop guard checking whole iterable instead of element.",
          phase_scope="applied", attempt_key="loop_guard_fixes",
          log_label="deterministic loop guard fix",
          gate_scope="opt_in", risk="aggressive"),
    _spec(containers.fix_index_helper_record_sync, "containers",
          ("paths", "on_before_write"),
          "Synchronize canonical records when helper updates secondary index.",
          phase_scope="applied", attempt_key="index_sync_fixes",
          log_label="deterministic index sync fix",
          gate_scope="opt_in", risk="aggressive"),
    _spec(patterns.fix_nonpositive_id_validation, "patterns",
          ("paths", "on_before_write"),
          "Add positivity guard to integer ID validation.",
          phase_scope="applied", attempt_key="id_validation_fixes",
          log_label="deterministic id validation fix",
          gate_scope="opt_in", risk="aggressive"),
    _spec(patterns.fix_prefix_rewrite_uses_old_prefix, "patterns",
          ("paths", "on_before_write"),
          "Fix prefix rewrite using old prefix instead of new.",
          phase_scope="applied", attempt_key="prefix_variable_fixes",
          log_label="deterministic prefix variable fix",
          gate_scope="opt_in", risk="aggressive"),
    _spec(patterns.fix_prefix_rewrite_missing_separator, "patterns",
          ("paths", "on_before_write"),
          "Restore separator dropped in prefix rewrite.",
          phase_scope="applied", attempt_key="prefix_separator_fixes",
          log_label="deterministic prefix separator fix",
          gate_scope="opt_in", risk="aggressive"),
)

# Ordering used by phase preflight after model edits; declared in one place so
# the executor does not encode fixer-specific call chains.
_PHASE_APPLIED_FIXER_IDS = (
    "fix_tuple_dataclass_replace_fields",
    "fix_container_membership_branch_key",
    "fix_identity_comprehension_flattening",
    "fix_return_accumulator_typo",
    "fix_object_container_delegation",
    "fix_nonpositive_id_validation",
    "fix_index_helper_record_sync",
    "fix_loop_guard_iterable_bug",
    "fix_method_keyword_argument_names",
    "fix_prefix_rewrite_missing_separator",
    "fix_prefix_rewrite_uses_old_prefix",
    "fix_missing_method_call_names",
    "fix_annotated_object_attribute_typos",
)


def phase_applied_fixers(*, aggressive: bool = False) -> tuple[FixerSpec, ...]:
    """Fixers that run over the applied path list in phase preflight order.

    Fixture-shaped/broad fixers are included only when aggressive opt-in is
    explicitly enabled.
    """
    by_id = {s.id: s for s in FIXERS}
    out = []
    for name in _PHASE_APPLIED_FIXER_IDS:
        spec = by_id.get(name)
        if spec is None:
            continue
        if not aggressive and spec.metadata.get("risk") == "aggressive":
            continue
        out.append(spec)
    return tuple(out)


def gate_fixers(*, opt_in: bool = False) -> tuple[FixerSpec, ...]:
    """Fixers eligible for failed-gate repair; opt-in ones need explicit permission."""
    out = []
    for spec in FIXERS:
        scope = spec.metadata.get("gate_scope")
        if scope == "always" or (scope == "opt_in" and opt_in):
            out.append(spec)
    return tuple(out)


def iter_fixers() -> tuple[FixerSpec, ...]:
    return FIXERS


def fixer_names() -> tuple[str, ...]:
    return tuple(s.id for s in FIXERS)


def get_fixer(name: str) -> FixerSpec | None:
    for s in FIXERS:
        if s.id == name:
            return s
    return None


def run_named_fixers(ws: Path, names: Iterable[str], *,
                     context: dict[str, Any] | None = None,
                     on_before_write=None) -> list[dict]:
    """Run named fixers in order, binding context from *context* by parameter.

    Unknown names are ignored (raises are not swallowed, matching legacy
    behaviour of explicit fixer calls).
    """
    ctx = dict(context or {})
    out: list[dict] = []
    for name in names:
        spec = get_fixer(name)
        if spec is None:
            continue
        kwargs: dict[str, Any] = {}
        for p in spec.params:
            if p == "on_before_write":
                if on_before_write is not None:
                    kwargs[p] = on_before_write
            elif p in ctx:
                kwargs[p] = ctx[p]
        out.extend(list(spec.fn(ws, **kwargs) or []))
    return out
