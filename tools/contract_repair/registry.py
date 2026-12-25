"""Registry metadata for deterministic contract repair fixers.

New fixers should be added to the appropriate concern module and registered
here; callers can enumerate metadata without editing every call site.
Each spec records the exact callable parameter names so a generic dispatcher
can bind a shared repair context.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from . import api_contracts, containers, names, patterns, retry, storage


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
          fixer_id="fix_visible_contract"),
    _spec(retry.fix_counter_recording, "retry",
          ("evidence_text", "on_before_write"),
          "Wire sibling counter recorder calls into retry loops."),
    _spec(storage.fix_reused_cursor_fetch, "storage",
          ("text", "on_before_write"),
          "Materialise repeated sqlite cursor fetchall() results."),
    _spec(storage.fix_sqlite_cache_contract, "storage",
          ("task", "preflight_info", "on_before_write"),
          "Synthesize missing sqlite cache contract members."),
    _spec(names.fix_self_attribute_and_row_key_typos, "names",
          ("text", "on_before_write"),
          "Repair drifted self attributes, ignored ctor params and row keys."),
    _spec(names.fix_unknown_self_mapping_attribute, "names",
          ("evidence_text", "paths", "on_before_write"),
          "Repair unknown self mapping attribute from AttributeError evidence."),
    _spec(names.fix_annotated_object_attribute_typos, "names",
          ("paths", "on_before_write"),
          "Repair variable attribute typos using class annotations."),
    _spec(names.fix_method_keyword_argument_names, "names",
          ("paths", "on_before_write"),
          "Repair wrong keyword argument names for sibling methods."),
    _spec(names.fix_missing_method_call_names, "names",
          ("paths", "on_before_write"),
          "Repair calls to missing class methods."),
    _spec(names.fix_function_local_undefined_references, "names",
          ("evidence_text", "on_before_write"),
          "Repair undefined names inside function scopes."),
    _spec(containers.fix_tuple_dataclass_replace_fields, "containers",
          ("paths", "on_before_write"),
          "Wrap list/set values for tuple-annotated dataclass fields."),
    _spec(containers.fix_container_membership_branch_key, "containers",
          ("paths", "on_before_write"),
          "Fix emptiness check using removed member instead of mapping key."),
    _spec(containers.fix_object_container_delegation, "containers",
          ("paths", "on_before_write"),
          "Delegate mapping operations to a private dict field."),
    _spec(containers.fix_return_accumulator_typo, "containers",
          ("paths", "on_before_write"),
          "Return accumulated list instead of input parameter."),
    _spec(containers.fix_identity_comprehension_flattening, "containers",
          ("paths", "on_before_write"),
          "Flatten identity nested comprehension generator."),
    _spec(containers.fix_loop_guard_iterable_bug, "containers",
          ("paths", "on_before_write"),
          "Fix loop guard checking whole iterable instead of element."),
    _spec(containers.fix_index_helper_record_sync, "containers",
          ("paths", "on_before_write"),
          "Synchronize canonical records when helper updates secondary index."),
    _spec(patterns.fix_nonpositive_id_validation, "patterns",
          ("paths", "on_before_write"),
          "Add id <= 0 guard to integer ID validation."),
    _spec(patterns.fix_prefix_rewrite_uses_old_prefix, "patterns",
          ("paths", "on_before_write"),
          "Fix prefix rewrite using old prefix instead of new."),
    _spec(patterns.fix_prefix_rewrite_missing_separator, "patterns",
          ("paths", "on_before_write"),
          "Restore separator dropped in prefix rewrite."),
)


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
