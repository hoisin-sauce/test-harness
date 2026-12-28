"""Experimental prompt variants for invariant test generation.

The API card is now part of the default prompt in invariant_tests.py; this
module keeps the earlier experiment entry points as thin shims and hosts the
next A/B candidate: small, independent, one-scenario-per-test prompts.
"""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it

SCENARIO_RULES = (
    "Write SMALL, INDEPENDENT tests: one scenario per test function, with fresh "
    "objects created inside each test. Never chain scenarios through shared "
    "mutable state, and never rely on a previous test having run. Prefer plain "
    "fake objects (class with the exact method signature) over mocks.\n"
)


def api_card(inv: dict, ws: Path) -> str:
    """Shim for invariant_tests.api_card (kept for the A/B harness)."""
    return it.api_card(inv, ws)


def build_prompt_with_api_card(inv: dict, ws: Path,
                               tests_per_invariant: int = it.DEFAULT_TESTS_PER_INVARIANT
                               ) -> list[dict]:
    return it.build_generation_prompt(inv, ws, tests_per_invariant,
                                      include_api_card=True)


def build_prompt_single_scenario(inv: dict, ws: Path,
                                 tests_per_invariant: int = it.DEFAULT_TESTS_PER_INVARIANT
                                 ) -> list[dict]:
    """Default prompt + independent-scenario rules (A/B candidate)."""
    msgs = it.build_generation_prompt(inv, ws, tests_per_invariant)
    msgs = [dict(m) for m in msgs]
    marker = "Reply with the tests"
    content = msgs[1]["content"]
    if marker in content:
        msgs[1]["content"] = content.replace(marker, SCENARIO_RULES + "\n" + marker, 1)
    else:
        msgs[1]["content"] = content + "\n" + SCENARIO_RULES
    return msgs
