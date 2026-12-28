"""Generic helpers for test-blind design prompt variants."""
from __future__ import annotations


def blind_note(test_blind: bool) -> str:
    if not test_blind:
        return ""
    return (
        "\n\nTEST-BLIND MODE: No visible or hidden tests are available; "
        "derive requirements, the API contract, invariants and designed tests "
        "only from SPEC, REQUIREMENTS and API CONTRACT. Do not assume, request "
        "or infer from test files."
    )


def requirements_source_hint(item: object, evidence: object,
                             spec_count: int, test_blind: bool,
                             visible_map: object) -> str:
    base = (f"- requirements_source {item}: {evidence}; "
            f"use spec:1..spec:{spec_count} (spec:0 is also accepted)")
    if test_blind:
        return base
    vis_names = sorted({
        n for names in (visible_map or {}).values() for n in names})
    return (base + f" or test:<name> where visible test names are {vis_names}")
