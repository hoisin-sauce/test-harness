"""Generic dependency/protocol test-generation prompt helper (compatibility).

The earlier domain-specific package has been replaced by schema-level rules:
identify injected parameters, interfaces, callables, constants and exceptions
from the target source/contract, and derive concrete fake objects/callables
with exact signatures.  No fixture names, error classes or algorithms are
embedded here.
"""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it

PROTOCOL_USAGE_RULES = '''
DEPENDENCY/PROTOCOL USAGE RULES (derive all concrete names, signatures and
values from the TARGET SOURCE, contract and invariant; do not invent
placeholder modules or values):
- When a parameter is documented as an injected interface object, build a
  plain fake object implementing exactly the documented methods/signatures and
  record calls; do not pass a bare function where an object is required.
- When a parameter is documented as a callable, pass a recording callable with
  the documented signature, never a bare list or number.
- Use the exact declared constants, defaults, ordered sequence/index clamping,
  attempt counts and exception classes shown in the source and contract.
- A response/result is successful only when the source/contract treats it as
  success; each documented failure class follows its stated error path.
- For must-raise cases use `pytest.raises(<exact declared exception class>)`
  or a try/except for that exact class. NEVER write a constant assertion such
  as `assert False` (it is rejected as a tautology).
- Include a reference matrix over operation/input sequences x documented
  parameter settings, asserting exact calls/results/side effects where the
  contract states them.
'''


def build_retry_prompt(inv: dict, ws: Path, tests_per_invariant: int = 2, *,
                       include_source: bool = True,
                       include_api_card: bool = True,
                       include_exemplar: bool = False) -> list[dict]:
    """Compatibility entry point returning generic protocol-test guidance."""
    msgs = it.build_generation_prompt(
        inv, ws, tests_per_invariant,
        include_source=include_source, include_api_card=include_api_card,
        include_exemplar=include_exemplar)
    user = msgs[1]["content"]
    if "Reply with the tests and counterexample mutations as JSON now." in user:
        user = user.replace(
            "Reply with the tests and counterexample mutations as JSON now.",
            PROTOCOL_USAGE_RULES + "\nReply with the tests and counterexample "
            "mutations as JSON now.")
    else:
        user += "\n" + PROTOCOL_USAGE_RULES
    return [msgs[0], {"role": "user", "content": user}]
