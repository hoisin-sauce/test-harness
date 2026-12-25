"""Retry-domain prompt package (experimental methodology candidate).

Targets the concrete failure modes seen in the archived retry logs:
  - passing a bare function where a client object with .get(url) is expected;
  - confusion over sleep/backoff indices (first retry waits BACKOFF[0]);
  - uncaught SourceError in negative tests;
  - repair replies using `assert False` (rejected by the tautology guard).

The package adds a worked retry-domain FakeClient example and explicit
pytest.raises / exact-backoff rules to the generation prompt.  Wired behind
CAP_BENCH_RETRY_PROMPT=1; staged for the next simulation.
"""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it

RETRY_EXAMPLE = '''
RETRY-DOMAIN USAGE RULES (derive all concrete names/values from the TARGET
SOURCE and invariant; do not invent placeholder modules or status values):
- The `client` argument is a client OBJECT, not a bare function. Build a plain
  fake client class inside the test with `.get(url)` returning a response object
  exposing `.status_code`, and record calls.
- Pass `sleep=sleeps.append` (a callable recording delays), never a list/number.
- Use the exact retryable status set, backoff sequence/index clamping, attempt
  count, defaults and custom error class shown in the source.
- A response outcome is successful only for the statuses the source treats as
  success; retryable statuses are handled by the loop; other >=400 statuses
  follow the source's error path.
- For must-raise cases use `pytest.raises(<exact source error class>)` or a
  try/except for that exact class. NEVER write a constant assertion such as
  `assert False` (it is rejected as a tautology).
- Include a reference matrix over status sequences x retry counts, asserting
  exact call count and exact sleep sequence.
'''


def build_retry_prompt(inv: dict, ws: Path, tests_per_invariant: int = 2, *,
                       include_source: bool = True,
                       include_api_card: bool = True,
                       include_exemplar: bool = False) -> list[dict]:
    msgs = it.build_generation_prompt(
        inv, ws, tests_per_invariant,
        include_source=include_source, include_api_card=include_api_card,
        include_exemplar=include_exemplar)
    user = msgs[1]["content"]
    if "Reply with the tests and counterexample mutations as JSON now." in user:
        user = user.replace("Reply with the tests and counterexample mutations as JSON now.",
                            RETRY_EXAMPLE + "\nReply with the tests and counterexample mutations as JSON now.")
    else:
        user += "\n" + RETRY_EXAMPLE
    return [msgs[0], {"role": "user", "content": user}]
