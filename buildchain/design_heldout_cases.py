"""Held-out design benchmark fixtures.

Each case has:

- a PUBLIC task (spec lines + minimal visible probe test) that may be shown to
  the planner / model;
- a PUBLIC reference contract/invariant pair used only by the CPU selftest and
  by the grader's rubric;
- GRADING-ONLY held-out implementation sources, gold tests and gold mutants.

The held-out implementation/tests/mutants never enter planner or invariant-test
prompts.  Grading applies held-out mutants to an implementation and executes
tests derived from the planner-created invariants to prove the invariants hold
on the implementation and are not vacuous.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BB = _load("heldout_blackbox_gold", TOOLS / "test_invariant_blackbox_gold.py")
_G1 = _load("heldout_gold1", TOOLS / "test_invariant_gold.py")
_G10 = _load("heldout_gold10", TOOLS / "test_invariant_gold10.py")


def _clauses(*items):
    """Each clause: id + all_of list of alternative-term groups."""
    out = []
    for cid, groups in items:
        out.append({"id": cid, "all_of": groups})
    return out


# ==========================================================================
# H1: bounded recent-items window (public class API, snapshot semantics)
# ==========================================================================
_H1_VISIBLE = '''\
from queuepkg.window import RecentWindow


def test_recent_window_probe():
    w = RecentWindow(2)
    assert w.push("a") is None
    assert w.push("b") is None
    assert w.items() == ["a", "b"]
'''

_H1_CONTRACT = {
    "exports": [
        {"module": "queuepkg.window", "symbol": "RecentWindow",
         "kind": "class", "signature": "RecentWindow(capacity)",
         "parameters": {"capacity": "maximum number of items kept; int (not bool) >= 1"},
         "returns": "RecentWindow instance with an empty window",
         "raises": ["ValueError: when capacity is not an int (not bool) >= 1"],
         "behavior": [
             "stores the most recent capacity pushed items",
             "rejects invalid capacity with ValueError",
         ],
         "testability": "pure in-memory object; no I/O"},
        {"module": "queuepkg.window", "symbol": "RecentWindow.push",
         "kind": "method", "signature": "push(self, item)",
         "parameters": {"item": "item appended to the window"},
         "returns": "None", "raises": [],
         "behavior": [
             "appends item and drops the oldest item when the window is full",
             "returns None",
         ],
         "testability": "pure in-memory call"},
        {"module": "queuepkg.window", "symbol": "RecentWindow.items",
         "kind": "method", "signature": "items(self)", "parameters": {},
         "returns": "fresh list copy ordered oldest to newest",
         "raises": [],
         "behavior": [
             "returns a fresh list snapshot ordered oldest to newest",
             "pushes beyond capacity never exceed capacity and never mutate earlier snapshots",
         ],
         "testability": "pure in-memory call"},
    ],
    "testability": ["pure in-memory objects; no I/O"],
}

_CASES = []

_CASES.append({
    "id": "H1_recent_window",
    "title": "Bounded recent-items window",
    "package": "queuepkg",
    "rel": "queuepkg/window.py",
    "target": "queuepkg.window:RecentWindow",
    "required_files": ["queuepkg/window.py"],
    "spec": [
        "Create queuepkg/window.py exposing class RecentWindow(capacity).",
        "capacity must be an int (not bool) >= 1, otherwise raise ValueError; the window starts empty.",
        "push(item) appends item, drops the oldest item when the window exceeds capacity, and returns None.",
        "items() returns a fresh list copy ordered oldest to newest; mutating the returned list does not affect the window, and pushes beyond capacity never exceed capacity or change earlier snapshots.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h1_recent_window.py",
                       "code": _H1_VISIBLE}],
    "gold_files": {"queuepkg/__init__.py": "",
                   "queuepkg/window.py": _BB.WINDOW_SRC},
    "gold_contract": _H1_CONTRACT,
    "reference_invariants": [{
        "id": "H1-I1", "statement": _BB.WINDOW_INVARIANT["statement"],
        "target": "queuepkg.window:RecentWindow",
        "contract_refs": ["RecentWindow", "RecentWindow.push", "RecentWindow.items"],
        "covers": ["RecentWindow", "RecentWindow.push", "RecentWindow.items"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_window_black_box", "kind": "positive",
                    "code": _BB.WINDOW_CODE}],
    "gold_mutations": _BB.WINDOW_MUTATIONS,
    "clauses": _clauses(
        ("capacity_validation", [["capacity"], ["valueerror"], ["bool"], ["int"]]),
        ("push_eviction", [["push"], ["oldest", "evict"], ["none"]]),
        ("items_snapshot_order", [["items"], ["copy", "fresh", "snapshot"],
                                  ["oldest", "order"]]),
        ("capacity_bound", [["capacity"], ["exceed", "bound", "most recent",
                                            "<= capacity", "at most capacity",
                                            "last min", "last `min", "min(n",
                                            "len(items", "no more than capacity"]]),
    ),
})


# ==========================================================================
# H2: integer discount (kw-only default, validation, floor clamp)
# ==========================================================================
_H2_VISIBLE = '''\
from pricetag.pricing import discount_cents


def test_discount_probe():
    assert discount_cents(1000, 25) == 750
    assert discount_cents(1000, 50, minimum=600) == 600
    assert discount_cents(0, 0, minimum=500) == 500
'''

_H2_INVARIANT_STATEMENT = (
    "discount_cents(cents, percent, *, minimum=0) returns the int "
    "max(minimum, cents - (cents * percent // 100)); cents and minimum must be "
    "ints (not bool) >= 0 and percent must be an int (not bool) in 0..100, "
    "otherwise ValueError is raised; default minimum is 0; percent 0 returns "
    "max(minimum, cents) and percent 100 returns minimum; integer floor "
    "division is used and the result is always an int"
)

_H2_CONTRACT = {
    "exports": [
        {"module": "pricetag.pricing", "symbol": "discount_cents",
         "kind": "function",
         "signature": "discount_cents(cents, percent, *, minimum=0)",
         "parameters": {
             "cents": "integer cents to discount; int (not bool) >= 0",
             "percent": "integer discount percentage in 0..100; int (not bool)",
             "minimum": "minimum discounted result in cents; int (not bool) >= 0",
         },
         "returns": "int discounted cents clamped to minimum",
         "raises": ["ValueError: invalid cents, percent or minimum"],
         "behavior": [
             "validates ints (not bools) and ranges: cents >= 0, percent in 0..100, minimum >= 0, otherwise ValueError",
             "subtracts floor(cents * percent // 100) using integer floor division from cents",
             "returns max(minimum, discounted) with default minimum 0; the minimum floor always applies, so percent 0 returns max(minimum, cents) and percent 100 returns minimum",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_CASES.append({
    "id": "H2_discount_cents",
    "title": "Integer discount with validation and floor clamp",
    "package": "pricetag",
    "rel": "pricetag/pricing.py",
    "target": "pricetag.pricing:discount_cents",
    "required_files": ["pricetag/pricing.py"],
    "spec": [
        "Create pricetag/pricing.py exposing function discount_cents(cents, percent, *, minimum=0).",
        "cents and minimum must be ints (not bools) >= 0, and percent must be an int (not bool) in 0..100; otherwise raise ValueError.",
        "The discount subtracts cents * percent // 100 (integer floor) from cents and returns max(minimum, discounted) as an int for every valid percentage.",
        "minimum defaults to 0; the minimum floor always applies, so percent 0 returns max(minimum, cents) and percent 100 returns minimum (including when minimum > cents).",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h2_discount.py",
                       "code": _H2_VISIBLE}],
    "gold_files": {"pricetag/__init__.py": "",
                   "pricetag/pricing.py": _BB.PRICE_SRC},
    "gold_contract": _H2_CONTRACT,
    "reference_invariants": [{
        "id": "H2-I1", "statement": _H2_INVARIANT_STATEMENT,
        "target": "pricetag.pricing:discount_cents",
        "contract_refs": ["discount_cents"],
        "covers": ["discount_cents", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_discount_black_box", "kind": "property",
                    "code": _BB.PRICE_CODE}],
    "gold_mutations": _BB.PRICE_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["cents"], ["percent"], ["minimum"],
                        ["valueerror"], ["bool"], ["int"]]),
        ("floor_formula", [["floor", "//"], ["percent"], ["cents"]]),
        ("default_minimum", [["minimum"], ["default"], ["0"]]),
        ("clamp", [["max", "clamp", "floor"], ["minimum"],
                   ["percent 0", "0 returns cents", "0 returns", "0, minimum",
                    "percent=0", "percent is 0", ", 0,"]]),
        ("boundary_percent", [
            ["percent 100", "100 returns minimum", "100, minimum",
             "percent = 100", "percent =100", "percent=100",
             "percent is 100", ", 100", "100 yields minimum", "100 yields"],
            ["minimum", "percent == 0", "percent = 0", "percent 0",
             "0 yields", "0 returns"],
        ]),
    ),
    "invariant_clauses": _clauses(
        ("validation", [["cents"], ["percent"], ["minimum"],
                        ["valueerror"], ["bool"], ["int"]]),
        ("floor_formula", [["floor", "//"], ["percent"], ["cents"]]),
        ("clamp", [["max", "clamp", "floor"], ["minimum"],
                   ["percent 0", "percent = 0", "percent == 0",
                    "0 returns", "0 yields", "0, minimum", ", 0,"]]),
        ("boundary_percent", [["percent 100", "100 returns minimum",
                               "100, minimum", "percent = 100",
                               "percent=100", "percent == 100",
                               ", 100", "100 yields minimum", "100 yields"]]),
    ),
})


# ==========================================================================
# H3: slug normalization with max-length truncation
# ==========================================================================
_H3_VISIBLE = '''\
from textpkg.slug import slugify


def test_slug_probe():
    assert slugify("  Hello,   World!  ") == "hello-world"
    assert slugify("alpha beta gamma", max_len=10) == "alpha-beta"
'''

_H3_CONTRACT = {
    "exports": [
        {"module": "textpkg.slug", "symbol": "slugify",
         "kind": "function",
         "signature": "slugify(text, *, max_len=None)",
         "parameters": {
             "text": "input text; must be a str",
             "max_len": "optional maximum slug length; None or int (not bool) >= 1",
         },
         "returns": "normalized slug string",
         "raises": ["ValueError: non-str text or invalid max_len"],
         "behavior": [
             "rejects non-str text and max_len that is not None or int (not bool) >= 1 with ValueError",
             "lowercases text, replaces every run of non-alphanumeric characters with one hyphen, and strips leading/trailing hyphens",
             "truncates the slug to at most max_len characters and removes any trailing hyphen left by truncation; default max_len is None",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_CASES.append({
    "id": "H3_slugify",
    "title": "Slug normalization and bounded truncation",
    "package": "textpkg",
    "rel": "textpkg/slug.py",
    "target": "textpkg.slug:slugify",
    "required_files": ["textpkg/slug.py"],
    "spec": [
        "Create textpkg/slug.py exposing only the function slugify(text, *, max_len=None); no other public names are part of the API.",
        "text must be a str; max_len must be None or an int (not bool) >= 1, otherwise raise ValueError.",
        "Lowercase text, replace every maximal run of non-alphanumeric characters with one hyphen, and strip leading/trailing hyphens; a character is alphanumeric when Python's str.isalnum() returns True (Unicode-aware), and an empty input or input with no alphanumeric characters returns the empty string.",
        "When max_len is not None, truncate the stripped slug to at most max_len characters and remove any trailing hyphen left by truncation; default max_len is None.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h3_slug.py",
                       "code": _H3_VISIBLE}],
    "gold_files": {"textpkg/__init__.py": "",
                   "textpkg/slug.py": _BB.SLUG_SRC},
    "gold_contract": _H3_CONTRACT,
    "reference_invariants": [{
        "id": "H3-I1", "statement": _BB.SLUG_INVARIANT["statement"],
        "target": "textpkg.slug:slugify",
        "contract_refs": ["slugify"],
        "covers": ["slugify", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_slug_black_box", "kind": "property",
                    "code": _BB.SLUG_CODE}],
    "gold_mutations": _BB.SLUG_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["text"], ["max_len"], ["valueerror"],
                        ["non-str", "str"], ["none"]]),
        ("normalise", [["lowercase", "lower"],
                       ["non-alphanumeric", "non alphanumeric",
                        "not alphanumeric", "no alphanumeric",
                        "alphanumeric", "isalnum"],
                       ["hyphen"],
                       ["strip", "leading", "trailing", "rstrip",
                        "lstrip"]]),
        ("truncate", [["max_len"], ["truncat"], ["trailing hyphen", "rstrip"]]),
    ),
})


# ==========================================================================
# H4: retry/backoff with injected client protocol, clock-free sleep, constants
# ==========================================================================
_H4_VISIBLE = '''\
from netpkg.client import BACKOFF, RETRYABLE, SourceError, get_with_retries


class Resp:
    def __init__(self, status_code):
        self.status_code = status_code


class Client:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        return Resp(self.statuses.pop(0))


def test_retry_probe():
    sleeps = []
    c = Client([500, 200])
    r = get_with_retries(c, "u", sleep=sleeps.append, retries=2)
    assert r.status_code == 200
    assert len(c.calls) == 2
    assert sleeps == [0.1]
    assert RETRYABLE == {429, 500, 502, 503, 504}
    assert BACKOFF == (0.1, 0.2)
'''

_H4_INVARIANT_STATEMENT = (
    "get_with_retries(client, url, *, sleep=lambda s: None, retries=2) calls "
    "client.get(url) up to retries+1 attempts: it retries statuses in "
    "RETRYABLE (429, 500, 502, 503, 504) by calling sleep with BACKOFF values "
    "(0.1, 0.2) clamped to the last delay, returns the first non-retryable "
    "response, raises SourceError immediately on other error statuses >= 400 "
    "without retrying, and raises SourceError after retries are exhausted; "
    "default retries is 2 and default sleep is a no-op"
)

_H4_CONTRACT = {
    "exports": [
        {"module": "netpkg.client", "symbol": "get_with_retries",
         "kind": "function",
         "signature": "get_with_retries(client, url, *, sleep=lambda s: None, retries=2)",
         "parameters": {
             "client": "injected client implementing get(url) returning a response with status_code",
             "url": "URL forwarded to client.get(url)",
             "sleep": "injected sleep callback called with BACKOFF delay seconds",
             "retries": "number of extra retries; int >= 0, default 2",
         },
         "returns": "first non-retryable response object",
         "raises": ["SourceError: non-retryable error status >= 400 or exhausted retries"],
         "behavior": [
             "calls client.get(url) up to retries + 1 attempts",
             "retries statuses in RETRYABLE (429, 500, 502, 503, 504)",
             "calls sleep with BACKOFF (0.1, 0.2) clamped to the last delay and retries",
             "returns first response whose status_code is not retryable",
             "raises SourceError immediately for other error statuses >= 400 without retrying and after retries are exhausted",
             "default retries is 2 and default sleep is a no-op callable",
         ],
         "testability": "inject fake client get(url) protocol and fake sleep callback; no real network or sleep"},
        {"module": "netpkg.client", "symbol": "SourceError",
         "kind": "exception", "parameters": {}, "returns": "",
         "behavior": ["exception raised on non-retryable error status or exhausted retries"],
         "when": "non-retryable error status >= 400 or exhausted retries",
         "bases": ["Exception"], "testability": "raised in memory; no I/O"},
        {"module": "netpkg.client", "symbol": "RETRYABLE",
         "kind": "constant", "parameters": {}, "returns": "",
         "value": [429, 500, 502, 503, 504],
         "behavior": ["exact retryable HTTP status set 429, 500, 502, 503, 504"],
         "testability": "module constant; no I/O"},
        {"module": "netpkg.client", "symbol": "BACKOFF",
         "kind": "constant", "parameters": {}, "returns": "",
         "value": [0.1, 0.2],
         "behavior": ["backoff delay sequence (0.1, 0.2) clamped to the last delay"],
         "testability": "module constant; no I/O"},
        {"module": "netpkg.client", "symbol": "client.get",
         "kind": "protocol", "signature": "get(url)",
         "parameters": {"url": "request URL"},
         "returns": "response object exposing status_code",
         "raises": [],
         "behavior": ["returns a transport response with status_code for url"],
         "testability": "injected fake client protocol; no real network"},
    ],
    "testability": ["inject fake client get(url) and fake sleep callback; no real network or sleep"],
}

_CASES.append({
    "id": "H4_get_with_retries",
    "title": "Retry/backoff client with injected sleep protocol",
    "package": "netpkg",
    "rel": "netpkg/client.py",
    "target": "netpkg.client:get_with_retries",
    "required_files": ["netpkg/client.py"],
    "spec": [
        "Create netpkg/client.py exposing RETRYABLE = {429, 500, 502, 503, 504}, BACKOFF = (0.1, 0.2), public exception class SourceError(Exception) (a plain Exception subclass with no extra required attributes), and get_with_retries(client, url, *, sleep=lambda s: None, retries=2).",
        "client implements get(url) returning an object with status_code; sleep is injectable and called with a delay in seconds; no real network or sleep is used.",
        "Call client.get(url) up to retries + 1 attempts; return the first response whose status_code is not in RETRYABLE.",
        "For retryable statuses in RETRYABLE, if attempts remain call sleep with the exact BACKOFF[min(attempt, len(BACKOFF) - 1)] delay (clamped to the last delay) then retry; otherwise raise SourceError without calling sleep after the final failed attempt. RETRYABLE takes precedence over the non-retryable >=400 error check.",
        "For any other error status >= 400 raise SourceError immediately without retrying; default retries is 2 (an int >= 0; negative or non-int retries values are outside the contract and no validation is required), and default sleep is a no-op callable.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h4_retry.py",
                       "code": _H4_VISIBLE}],
    "gold_files": {"netpkg/__init__.py": "",
                   "netpkg/client.py": _G1.CLIENT_SRC},
    "gold_contract": _H4_CONTRACT,
    "reference_invariants": [{
        "id": "H4-I1", "statement": _H4_INVARIANT_STATEMENT,
        "target": "netpkg.client:get_with_retries",
        "contract_refs": ["get_with_retries", "SourceError", "RETRYABLE",
                          "BACKOFF", "client.get"],
        "covers": ["get_with_retries", "SourceError", "RETRYABLE",
                   "BACKOFF", "client.get"],
        "oracle": "relation"}],
    "gold_tests": [
        {"name": "test_retry_behavior", "kind": "positive",
         "code": _G1.RETRY_CODE_A},
        {"name": "test_retry_matrix", "kind": "property",
         "code": _G1.RETRY_CODE_B},
    ],
    "gold_mutations": _G1.RETRY_MUTATIONS,
    "clauses": _clauses(
        ("signature_defaults", [["get_with_retries"], ["retries=2"],
                                ["sleep"], ["client.get"]]),
        ("retryable_set", [["retryable"], ["429"], ["500"], ["502"],
                           ["503"], ["504"]]),
        ("backoff_clamp", [["backoff"], ["clamp", "last delay"]]),
        ("non_retryable_error", [["sourceerror"],
                                 ["without retrying", "immediately",
                                  "immediate", "non-retryable",
                                  "not in retryable"]]),
        ("exhaustion", [["exhaust", "last attempt", "retries+1", "retries + 1"]]),
    ),
})


# ==========================================================================
# H5: fixed-window limiter with injected clock and per-key quota
# ==========================================================================
_H5_VISIBLE = '''\
from windowpkg.limiter import WindowLimiter


def test_window_limiter_probe():
    now = [0.0]
    lim = WindowLimiter(2, 10, lambda: now[0])
    assert lim.allow("k") is True
    assert lim.allow("k") is True
    assert lim.allow("k") is False
    now[0] = 10.0
    assert lim.allow("k") is True
'''

_H5_CONTRACT = {
    "exports": [
        {"module": "windowpkg.limiter", "symbol": "WindowLimiter",
         "kind": "class", "signature": "WindowLimiter(limit, window, clock)",
         "parameters": {
             "limit": "max allowed calls per key per window; int (not bool) >= 1",
             "window": "fixed window length in seconds; int (not bool) >= 1",
             "clock": "injected zero-argument callable returning current seconds",
         },
         "returns": "WindowLimiter instance", "raises": [
             "ValueError: limit/window not int >= 1 (not bool) or clock not callable"],
         "behavior": [
             "validates int limit and window >= 1 (not bool) and callable clock with ValueError",
             "tracks counts per key and window index int(clock() // window)",
         ],
         "testability": "inject a zero-argument clock callable returning seconds; no real time sleep"},
        {"module": "windowpkg.limiter", "symbol": "WindowLimiter.allow",
         "kind": "method", "signature": "allow(self, key)",
         "parameters": {"key": "rate-limit key"},
         "returns": "True when quota is available else False", "raises": [],
         "behavior": [
             "returns True and increments the count when count < limit, otherwise returns False without consuming quota",
             "entering a new window resets that key's count; keys are independent and old window counts are discarded; a reading exactly at window * index starts the new window; at most limit allows per key per window",
         ],
         "testability": "injected clock callable; no real time"},
    ],
    "testability": ["inject zero-argument clock callable; no real time or sleep"],
}

_CASES.append({
    "id": "H5_window_limiter",
    "title": "Fixed-window rate limiter with injected clock",
    "package": "windowpkg",
    "rel": "windowpkg/limiter.py",
    "target": "windowpkg.limiter:WindowLimiter.allow",
    "required_files": ["windowpkg/limiter.py"],
    "spec": [
        "Create windowpkg/limiter.py exposing class WindowLimiter(limit, window, clock).",
        "limit and window must be ints (not bools) >= 1 and clock must be a zero-argument callable returning seconds; otherwise raise ValueError. clock() exceptions propagate unchanged; only single-threaded use is required, and keys passed to allow must be hashable (unhashable keys are outside the contract; no exception type is part of the contract raises list for them).",
        "Compute window index as int(clock() // window) and track counts per (key, window_index); allow(key) returns True and increments when count < limit, else returns False without consuming quota.",
        "Entering a new window resets that key's count; keys are independent and old window counts are logically discarded (only the current window index is consulted; storage eviction is not required); at most limit allows are granted per key per window, and a reading exactly at window * index starts the new window.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h5_window.py",
                       "code": _H5_VISIBLE}],
    "gold_files": {"windowpkg/__init__.py": "",
                   "windowpkg/limiter.py": _G10.WINDOW_SRC},
    "gold_contract": _H5_CONTRACT,
    "reference_invariants": [{
        "id": "H5-I1", "statement": _G10.WINDOW_INVARIANT["statement"],
        "target": "windowpkg.limiter:WindowLimiter.allow",
        "contract_refs": ["WindowLimiter", "WindowLimiter.allow"],
        "covers": ["WindowLimiter", "WindowLimiter.allow", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [
        {"name": "test_window_white_box", "kind": "positive",
         "code": _G10.WINDOW_CODE_A},
        {"name": "test_window_matrix", "kind": "property",
         "code": _G10.WINDOW_CODE_B},
    ],
    "gold_mutations": _G10.WINDOW_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["limit"], ["window"], ["bool"], ["int"],
                        ["valueerror"], ["clock"]]),
        ("window_index", [["clock"], ["window"], ["//", "window index"]]),
        ("allow_quota", [["allow"], ["true"], ["false"], ["count", "limit"]]),
        ("boundary_reset", [["new window", "reset", "restarts", "restart",
                             "new index", "starts window", "starts the new",
                             "differs from"],
                            ["old", "discard", "not carried over",
                             "never consulted", "older than"]]),
        ("keys_independent", [["keys", "key"],
                              ["independent", "other key", "other keys",
                               "do not share", "never changes", "each key",
                               "per key", "per-key", "independently"]]),
    ),
})


def discover_cases() -> list[dict]:
    """Return all held-out design benchmark cases."""
    return [dict(c) for c in _CASES]


def public_task(case: dict) -> dict:
    """Build the planner-visible task (never includes gold source/tests)."""
    return {
        "id": case["id"],
        "title": case["title"],
        "spec": list(case["spec"]),
        "required_files": list(case["required_files"]),
        "visible_test_paths": [vt["rel"] for vt in case["visible_tests"]],
    }


def public_payload(case: dict) -> dict:
    """Sanitised public description for leakage tests / dry-run output."""
    return {
        "id": case["id"],
        "title": case["title"],
        "spec": list(case["spec"]),
        "required_files": list(case["required_files"]),
        "visible_tests": [{"rel": vt["rel"], "code": vt["code"]}
                          for vt in case["visible_tests"]],
    }
