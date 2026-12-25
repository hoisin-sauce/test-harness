"""Multi-failure repair prompt.

The implementation now lives in `invariant_tests` (`failing_tests` and
`repair_messages_multi`) so `generate_validated` can use it without a circular
import; this module keeps the experiment entry points as shims.
"""
from __future__ import annotations

import invariant_tests as it

MAX_FAILURES = it.MAX_REPAIR_FAILURES


def failing_tests(chk: dict, tests: list[dict]) -> list[dict]:
    return it.failing_tests(chk, tests)


def repair_messages_multi(msgs: list[dict], prev_reply: str,
                          failures: list[dict]) -> list[dict]:
    return it.repair_messages_multi(msgs, prev_reply, failures)
