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

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
for _p in (str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_gold_data as _GD

_H1 = _GD.GOLD_DATA["H1"]
_H2 = _GD.GOLD_DATA["H2"]
_H3 = _GD.GOLD_DATA["H3"]
_H4 = _GD.GOLD_DATA["H4"]
_H5 = _GD.GOLD_DATA["H5"]


def _clauses(*items):
    """Each clause: id + all_of list of alternative-term groups."""
    out = []
    for cid, groups in items:
        out.append({"id": cid, "all_of": groups})
    return out


def _finalize_case(case: dict) -> dict:
    """Attach separate contract/invariant clauses and structured obligations.

    Obligations pair semantic clause groups with structured expected contract
    facts (exports, kinds, signatures, raises, constants, bases).  They are
    fixture truth data consumed by the generic grader.
    """
    cc = list(case.get("contract_clauses") or case.get("clauses") or [])
    ic = list(case.get("invariant_clauses") or case.get("clauses") or [])
    by_ic = {c.get("id"): c for c in ic if isinstance(c, dict)}
    domains = case.get("obligation_domains") or {}
    facts = case.get("obligation_facts") or {}
    obs: list[dict] = []
    for c in cc:
        if not isinstance(c, dict):
            continue
        oid = str(c.get("id") or "")
        matching = by_ic.get(oid) or {}
        obs.append({
            "id": oid,
            "domain": domains.get(oid, "behavior"),
            "contract_all_of": list(c.get("all_of") or []),
            "invariant_all_of": list(matching.get("all_of")
                                     or c.get("all_of") or []),
            "facts": list(facts.get(oid) or []),
        })
    seen = {o["id"] for o in obs}
    for c in ic:
        if not isinstance(c, dict):
            continue
        oid = str(c.get("id") or "")
        if oid in seen:
            continue
        obs.append({
            "id": oid,
            "domain": domains.get(oid, "behavior"),
            "contract_all_of": [],
            "invariant_all_of": list(c.get("all_of") or []),
            "facts": list(facts.get(oid) or []),
        })
    case["contract_clauses"] = cc
    case["invariant_clauses"] = ic
    case["obligations"] = obs
    case["clauses"] = cc
    return case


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
             "capacity may be passed positionally or by keyword; no public capacity attribute is required and exception message text is not graded",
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
        "capacity may also be passed by keyword; no extra public aliases or public capacity attribute are required, and exception message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h1_recent_window.py",
                       "code": _H1_VISIBLE}],
    "gold_files": {"queuepkg/__init__.py": "",
                   "queuepkg/window.py": _H1["src"]},
    "gold_contract": _H1_CONTRACT,
    "reference_invariants": [{
        "id": "H1-I1", "statement": _H1["invariant"]["statement"],
        "target": "queuepkg.window:RecentWindow",
        "contract_refs": ["RecentWindow", "RecentWindow.push", "RecentWindow.items"],
        "covers": ["RecentWindow", "RecentWindow.push", "RecentWindow.items"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_window_black_box", "kind": "positive",
                    "code": _H1["code"]}],
    "gold_mutations": _H1["mutations"],
    "clauses": _clauses(
        ("capacity_validation", [["capacity"], ["valueerror"], ["bool", "bools"],
                                 ["int", "ints", "integer", "integers"]]),
        ("push_eviction", [["push"], ["oldest", "evict", "evicts", "evicted",
                                      "eviction"], ["none"]]),
        ("items_snapshot_order", [["items"], ["copy", "copies", "fresh", "snapshot"],
                                  ["oldest", "order", "ordered"]]),
        ("capacity_bound", [["capacity"], ["exceed", "exceeds", "exceeded", "exceeding",
                                            "bound", "bounded",
                                            "most recent",
                                            "more than capacity",
                                            "greater than capacity",
                                            "never more than capacity",
                                            "<= capacity",
                                            "at most capacity",
                                            "no more than capacity", "len(items"]]),
    ),
    "obligation_domains": {
        "capacity_validation": "invalid_input",
        "push_eviction": "state_transition",
        "items_snapshot_order": "return_contract",
        "capacity_bound": "state_transition",
    },
    "obligation_facts": {
        "capacity_validation": [
            {"op": "export_present", "module": "queuepkg.window", "symbol": "RecentWindow"},
            {"op": "raises_includes", "module": "queuepkg.window", "symbol": "RecentWindow",
             "exception": "ValueError"},
        ],
        "items_snapshot_order": [
            {"op": "export_present", "module": "queuepkg.window", "symbol": "RecentWindow.items"},
        ],
    },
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
             "minimum is keyword-only so passing a third positional argument raises TypeError; the result is always an exact int (not bool or float), and exception message text is not graded",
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
        "minimum is keyword-only (a third positional argument raises TypeError); the result is always an exact int (not bool or float), and exception message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h2_discount.py",
                       "code": _H2_VISIBLE}],
    "gold_files": {"pricetag/__init__.py": "",
                   "pricetag/pricing.py": _H2["src"]},
    "gold_contract": _H2_CONTRACT,
    "reference_invariants": [{
        "id": "H2-I1", "statement": _H2_INVARIANT_STATEMENT,
        "target": "pricetag.pricing:discount_cents",
        "contract_refs": ["discount_cents"],
        "covers": ["discount_cents", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_discount_black_box", "kind": "property",
                    "code": _H2["code"]}],
    "gold_mutations": _H2["mutations"],
    "clauses": _clauses(
        ("validation", [["cents"], ["percent"], ["minimum"],
                        ["valueerror"], ["bool", "bools"],
                        ["int", "ints", "integer", "integers"]]),
        ("floor_formula", [["floor", "//", "integer floor"], ["percent"], ["cents"]]),
        ("default_minimum", [["minimum"], ["default", "defaults"], ["0"]]),
        ("clamp", [["max", "clamp", "clamps", "clamped", "floor", "floored", "flooring"], ["minimum"],
                   ["percent 0", "percent=0", "percent = 0", "percent == 0",
                    "percent is 0", "0 returns", "0 yields", "0, minimum",
                    ", 0,"]]),
        ("boundary_percent", [["percent 100", "percent=100", "percent = 100",
                               "percent == 100", "100 returns minimum",
                               "100 yields minimum", "100 yields", ", 100"],
                              ["minimum", "percent == 0", "percent = 0",
                               "percent 0", "0 yields", "0 returns"]]),
    ),
    "invariant_clauses": _clauses(
        ("validation", [["cents"], ["percent"], ["minimum"],
                        ["valueerror"], ["bool", "bools"],
                        ["int", "ints", "integer", "integers"]]),
        ("floor_formula", [["floor", "//", "integer floor"], ["percent"], ["cents"]]),
        ("default_minimum", [["minimum"], ["default", "defaults"], ["0"]]),
        ("clamp", [["max", "clamp", "clamps", "clamped", "floor", "floored", "flooring"], ["minimum"],
                   ["percent 0", "percent=0", "percent = 0", "percent == 0", "percent is 0",
                    "0 returns", "0 yields", "0, minimum", ", 0,"]]),
        ("boundary_percent", [["percent 100", "100 returns minimum",
                               "100, minimum", "percent = 100", "percent=100",
                               "percent == 100", ", 100", "100 yields minimum",
                               "100 yields"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "floor_formula": "computation",
        "default_minimum": "default_value",
        "clamp": "computation",
        "boundary_percent": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "pricetag.pricing",
             "symbol": "discount_cents"},
            {"op": "raises_includes", "module": "pricetag.pricing",
             "symbol": "discount_cents", "exception": "ValueError"},
        ],
        "floor_formula": [
            {"op": "signature_matches", "module": "pricetag.pricing",
             "symbol": "discount_cents",
             "signature": "discount_cents(cents, percent, *, minimum=0)"},
        ],
    },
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
             "alphanumeric uses Python str.isalnum() semantics (Unicode-aware) and lowercasing uses str.lower() rather than str.casefold(); empty or punctuation-only text yields the empty string; the result is a str and exception message text is not graded",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_CASES.append({
    "id": "H3_slugify",
    "title": "Slug normalization and bounded truncation",
    "expected_autonomous_status": "needs_clarification",
    "package": "textpkg",
    "rel": "textpkg/slug.py",
    "target": "textpkg.slug:slugify",
    "required_files": ["textpkg/slug.py"],
    "spec": [
        "Create textpkg/slug.py exposing function slugify(text, *, max_len=None).",
        "text must be a str; max_len must be None or an int (not bool) >= 1, otherwise raise ValueError.",
        "Lowercase text, replace every run of non-alphanumeric characters with one hyphen, and strip leading/trailing hyphens.",
        "When max_len is not None, truncate the slug to at most max_len characters and remove any trailing hyphen left by truncation; default max_len is None.",
        "Alphanumeric follows Python str.isalnum() semantics (Unicode letters and digits are kept) and lowercasing uses str.lower(), not str.casefold(); empty or punctuation-only text normalizes to the empty string, and exception message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h3_slug.py",
                       "code": _H3_VISIBLE}],
    "gold_files": {"textpkg/__init__.py": "",
                   "textpkg/slug.py": _H3["src"]},
    "gold_contract": _H3_CONTRACT,
    "reference_invariants": [{
        "id": "H3-I1", "statement": _H3["invariant"]["statement"],
        "target": "textpkg.slug:slugify",
        "contract_refs": ["slugify"],
        "covers": ["slugify", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [{"name": "test_slug_black_box", "kind": "property",
                    "code": _H3["code"]}],
    "gold_mutations": _H3["mutations"],
    "clauses": _clauses(
        ("validation", [["text"], ["max_len"], ["valueerror"],
                        ["non-str", "str", "string"], ["none"]]),
        ("normalise", [["lowercase", "lowercases", "lowercased", "lowercasing",
                        "lower case", "casefold", "case folding"],
                       ["non-alphanumeric", "non alphanumeric",
                        "not alphanumeric", "no alphanumeric",
                        "alphanumeric", "isalnum"],
                       ["hyphen", "hyphens", "dash", "dashes", "'-'"],
                       ["strip", "strips", "stripped", "stripping", "leading",
                        "trailing", "rstrip", "lstrip"]]),
        ("truncate", [["max_len"],
                      ["truncate", "truncates", "truncated", "truncating",
                       "truncation"],
                      ["trailing hyphen", "trailing dash", "trailing '-'",
                       "rstrip"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "normalise": "transformation",
        "truncate": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "textpkg.slug", "symbol": "slugify"},
            {"op": "raises_includes", "module": "textpkg.slug", "symbol": "slugify",
             "exception": "ValueError"},
        ],
        "normalise": [
            {"op": "signature_matches", "module": "textpkg.slug", "symbol": "slugify",
             "signature": "slugify(text, *, max_len=None)"},
        ],
    },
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
    "response unchanged, raises SourceError immediately on other error statuses "
    ">= 400 without retrying, and raises SourceError after retries are exhausted; "
    "default retries is 2, default sleep is a callable no-op, sleep and retries "
    "are keyword-only, retries=0 makes one attempt, sleep is never called after "
    "the terminal attempt, 3xx responses return normally, and error message text "
    "is not graded"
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
             "returns the exact response object from client.get without copying",
             "raises SourceError immediately for other error statuses >= 400 without retrying and after retries are exhausted",
             "default retries is 2 and default sleep is a callable no-op; sleep and retries are keyword-only, retries=0 makes one attempt, sleep is not called after the terminal attempt, and 3xx responses return normally",
             "error message text is not graded; RETRYABLE is a set, BACKOFF is a tuple, and SourceError is an Exception subclass",
         ],
         "testability": "inject fake client get(url) protocol and fake sleep callback; no real network or sleep"},
        {"module": "netpkg.client", "symbol": "SourceError",
         "kind": "exception", "parameters": {}, "returns": "",
         "behavior": ["exception raised on non-retryable error status or exhausted retries"],
         "when": "non-retryable error status >= 400 or exhausted retries",
         "bases": ["Exception"], "testability": "raised in memory; no I/O"},
        {"module": "netpkg.client", "symbol": "RETRYABLE",
         "kind": "constant", "value_kind": "set",
         "parameters": {}, "returns": "",
         "value": [429, 500, 502, 503, 504],
         "behavior": ["exact retryable HTTP status set 429, 500, 502, 503, 504"],
         "testability": "module constant; no I/O"},
        {"module": "netpkg.client", "symbol": "BACKOFF",
         "kind": "constant", "value_kind": "tuple",
         "parameters": {}, "returns": "",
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
    "expected_autonomous_status": "needs_clarification",
    "package": "netpkg",
    "rel": "netpkg/client.py",
    "target": "netpkg.client:get_with_retries",
    "required_files": ["netpkg/client.py"],
    "spec": [
        "Create netpkg/client.py exposing RETRYABLE = {429, 500, 502, 503, 504}, BACKOFF = (0.1, 0.2), class SourceError(Exception), and get_with_retries(client, url, *, sleep=lambda s: None, retries=2).",
        "client implements get(url) returning an object with status_code; sleep is injectable and called with a delay in seconds; no real network or sleep is used.",
        "Call client.get(url) up to retries + 1 attempts; return the first response whose status_code is not in RETRYABLE.",
        "For retryable statuses in RETRYABLE, if attempts remain call sleep with BACKOFF[min(attempt, len(BACKOFF) - 1)] (clamped to the last delay) then retry; otherwise raise SourceError.",
        "For any other error status >= 400 raise SourceError immediately without retrying; 3xx statuses return normally; default retries is 2 and default sleep is a callable no-op.",
        "RETRYABLE is a set of exactly those statuses, BACKOFF is a tuple of exactly those floats, and SourceError subclasses Exception; the returned response is the same object returned by client.get (no copy), sleep and retries are keyword-only, retries=0 makes exactly one attempt, sleep is called once per retry but never after the terminal attempt, and error message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h4_retry.py",
                       "code": _H4_VISIBLE}],
    "gold_files": {"netpkg/__init__.py": "",
                   "netpkg/client.py": _H4["src"]},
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
         "code": _H4["code_a"]},
        {"name": "test_retry_matrix", "kind": "property",
         "code": _H4["code_b"]},
    ],
    "gold_mutations": _H4["mutations"],
    "clauses": _clauses(
        ("signature_defaults", [["get_with_retries"], ["retries=2"],
                                ["sleep"], ["client.get"]]),
        ("retryable_set", [["retryable"], ["429"], ["500"], ["502"],
                           ["503"], ["504"]]),
        ("backoff_clamp", [["backoff"],
                           ["clamp", "clamps", "clamped", "clamping",
                            "last delay"]]),
        ("non_retryable_error", [["sourceerror"],
                                 ["without retrying", "immediately",
                                  "immediate", "non-retryable",
                                  "not in retryable"]]),
        ("exhaustion", [["exhaust", "exhausts", "exhausted", "exhausting",
                         "exhaustion", "last attempt", "retries+1",
                         "retries + 1"]]),
    ),
    "obligation_domains": {
        "signature_defaults": "api_surface",
        "retryable_set": "constant_value",
        "backoff_clamp": "computation",
        "non_retryable_error": "error_path",
        "exhaustion": "error_path",
    },
    "obligation_facts": {
        "signature_defaults": [
            {"op": "export_present", "module": "netpkg.client",
             "symbol": "get_with_retries"},
            {"op": "signature_matches", "module": "netpkg.client",
             "symbol": "get_with_retries",
             "signature": "get_with_retries(client, url, *, sleep=lambda s: None, retries=2)"},
        ],
        "retryable_set": [
            {"op": "constant_equals", "module": "netpkg.client",
             "symbol": "RETRYABLE", "value": [429, 500, 502, 503, 504],
             "value_kind": "set"},
            {"op": "constant_kind", "module": "netpkg.client",
             "symbol": "RETRYABLE", "value_kind": "set"},
        ],
        "backoff_clamp": [
            {"op": "constant_equals", "module": "netpkg.client",
             "symbol": "BACKOFF", "value": [0.1, 0.2],
             "value_kind": "tuple"},
        ],
        "non_retryable_error": [
            {"op": "export_kind", "module": "netpkg.client",
             "symbol": "SourceError", "kind": "exception"},
            {"op": "bases_include", "module": "netpkg.client",
             "symbol": "SourceError", "base": "Exception"},
            {"op": "raises_includes", "module": "netpkg.client",
             "symbol": "get_with_retries", "exception": "SourceError"},
        ],
    },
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
             "clock is called exactly once per allow call with its reading read fresh and never cached; clock exceptions propagate unchanged; keys must be hashable (behavior for unhashable keys is unspecified); error message text is not graded",
         ],
         "testability": "inject a zero-argument clock callable returning seconds; no real time sleep"},
        {"module": "windowpkg.limiter", "symbol": "WindowLimiter.allow",
         "kind": "method", "signature": "allow(self, key)",
         "parameters": {"key": "rate-limit key"},
         "returns": "exact bool True when quota is available else exact bool False", "raises": [],
         "behavior": [
             "returns exact bool True and increments the count when count < limit, otherwise returns exact bool False without consuming quota",
             "entering a new window resets that key's count; keys are independent and old window counts are discarded; a reading exactly at window * index starts the new window; at most limit allows per key per window",
         ],
         "testability": "injected clock callable; no real time"},
    ],
    "testability": ["inject zero-argument clock callable; no real time or sleep"],
}

_CASES.append({
    "id": "H5_window_limiter",
    "title": "Fixed-window rate limiter with injected clock",
    "expected_autonomous_status": "needs_clarification",
    "package": "windowpkg",
    "rel": "windowpkg/limiter.py",
    "target": "windowpkg.limiter:WindowLimiter.allow",
    "required_files": ["windowpkg/limiter.py"],
    "spec": [
        "Create windowpkg/limiter.py exposing class WindowLimiter(limit, window, clock).",
        "limit and window must be ints (not bools) >= 1 and clock must be a zero-argument callable returning seconds; otherwise raise ValueError.",
        "Compute window index as int(clock() // window) and track counts per (key, window_index); allow(key) returns True and increments when count < limit, else returns False without consuming quota.",
        "Entering a new window resets that key's count; keys are independent and old window counts are discarded; at most limit allows are granted per key per window, and a reading exactly at window * index starts the new window.",
        "clock is called exactly once per allow(key) invocation with a fresh reading (never cached) and exceptions raised by clock propagate unchanged; keys must be hashable (unhashable key behavior is unspecified); allow returns exact bool True or False; single-threaded use only; error message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h5_window.py",
                       "code": _H5_VISIBLE}],
    "gold_files": {"windowpkg/__init__.py": "",
                   "windowpkg/limiter.py": _H5["src"]},
    "gold_contract": _H5_CONTRACT,
    "reference_invariants": [{
        "id": "H5-I1", "statement": _H5["invariant"]["statement"],
        "target": "windowpkg.limiter:WindowLimiter.allow",
        "contract_refs": ["WindowLimiter", "WindowLimiter.allow"],
        "covers": ["WindowLimiter", "WindowLimiter.allow", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": [
        {"name": "test_window_white_box", "kind": "positive",
         "code": _H5["code_a"]},
        {"name": "test_window_matrix", "kind": "property",
         "code": _H5["code_b"]},
    ],
    "gold_mutations": _H5["mutations"],
    "clauses": _clauses(
        ("validation", [["limit"], ["window"], ["bool", "bools"],
                        ["int", "ints", "integer", "integers"],
                        ["valueerror"], ["clock"]]),
        ("window_index", [["clock"], ["window"],
                          ["//", "window index", "integer division"]]),
        ("allow_quota", [["allow"], ["true"], ["false"],
                         ["count", "counts", "quota", "limit"]]),
        ("boundary_reset", [["new window", "reset", "resets", "restarts",
                             "restart", "new index", "starts window",
                             "starts the new", "differs from"],
                            ["old", "discard", "discards", "discarded", "not carried over",
                             "never consulted", "older than"]]),
        ("keys_independent", [["keys", "key"],
                              ["independent", "other key", "other keys",
                               "do not share", "never changes", "each key",
                               "per key", "per-key", "independently"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "window_index": "computation",
        "allow_quota": "return_contract",
        "boundary_reset": "state_transition",
        "keys_independent": "state_transition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "windowpkg.limiter",
             "symbol": "WindowLimiter"},
            {"op": "raises_includes", "module": "windowpkg.limiter",
             "symbol": "WindowLimiter", "exception": "ValueError"},
            {"op": "signature_matches", "module": "windowpkg.limiter",
             "symbol": "WindowLimiter",
             "signature": "WindowLimiter(limit, window, clock)"},
        ],
        "allow_quota": [
            {"op": "export_present", "module": "windowpkg.limiter",
             "symbol": "WindowLimiter.allow"},
        ],
    },
})


# ==========================================================================
# H6: interval merging with input-immutability and strict validation
# ==========================================================================
_H6_VISIBLE = '''\
from rangepkg.intervals import merge_intervals


def test_merge_intervals_probe():
    spans = [(5, 7), (1, 3), (2, 6)]
    out = merge_intervals(spans)
    assert out == [(1, 7)]
    assert spans == [(5, 7), (1, 3), (2, 6)]
    assert merge_intervals([]) == []
'''

_H6_SRC = '''\
"""Normalize and merge overlapping or touching integer intervals."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def merge_intervals(spans):
    if not isinstance(spans, (list, tuple)):
        raise ValueError("spans must be a list or tuple")
    cleaned = []
    for item in spans:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each span must be a (start, end) pair")
        start, end = item
        if not _is_int(start) or not _is_int(end) or start > end:
            raise ValueError("span endpoints must be ints (not bool) with start <= end")
        cleaned.append((start, end))
    if not cleaned:
        return []
    cleaned.sort(key=lambda span: (span[0], span[1]))
    merged = [cleaned[0]]
    for start, end in cleaned[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end:
            if end > cur_end:
                merged[-1] = (cur_start, end)
        else:
            merged.append((start, end))
    return merged
'''

_H6_CONTRACT = {
    "exports": [
        {"module": "rangepkg.intervals", "symbol": "merge_intervals",
         "kind": "function", "signature": "merge_intervals(spans)",
         "parameters": {
             "spans": "list or tuple of (start, end) pairs with int (not bool) endpoints and start <= end",
         },
         "returns": "new list of disjoint (start, end) tuples sorted by start, merging overlapping or touching intervals",
         "raises": [
             "ValueError: spans is not a list or tuple, an item is not a 2-element pair, an endpoint is not an int (bool rejected), or start > end",
         ],
         "behavior": [
             "validates spans as a list or tuple of 2-element pairs of int endpoints (bool rejected) with start <= end; otherwise raises ValueError",
             "does not mutate the input and returns a new list containing (start, end) tuples sorted by start (then end)",
             "merges overlapping or touching intervals when next start <= current end into (min start, max end), including adjacent, nested and duplicate intervals",
             "negative endpoints and point intervals with start == end are valid; only start > end is invalid",
             "an empty input returns an empty list; even an already-normalized input list is not returned by identity",
             "each span item may be a list or tuple of two ints; sets, generators, mappings and other non-list/tuple containers are rejected; exception message text is not graded",
         ],
         "testability": "pure in-memory function on lists/tuples of integer pairs; no I/O"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H6_GOLD_TESTS = [{
    "name": "test_intervals_black_box",
    "kind": "property",
    "code": '''\
from rangepkg.intervals import merge_intervals


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_intervals_black_box_merge_and_edges():
    spans = [(5, 7), (1, 3), (2, 6)]
    snapshot = list(spans)
    out = merge_intervals(spans)
    assert out == [(1, 7)]
    assert isinstance(out, list)
    assert all(isinstance(x, tuple) for x in out)
    assert spans == snapshot
    assert merge_intervals([]) == []
    assert merge_intervals(()) == []
    assert merge_intervals([(0, 0)]) == [(0, 0)]
    assert merge_intervals([(-5, -1), (-4, 0)]) == [(-5, 0)]

    touch = [(1, 3), (3, 5), (10, 12), (2, 2), (10, 12), (4, 4)]
    snap2 = list(touch)
    assert merge_intervals(touch) == [(1, 5), (10, 12)]
    assert touch == snap2
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
    assert merge_intervals([(7, 8), (1, 2), (5, 6)]) == [
        (1, 2), (5, 6), (7, 8)]
    assert merge_intervals(((4, 5), (1, 4))) == [(1, 5)]
    assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]
    assert merge_intervals([(0, 0), (1, 1)]) == [(0, 0), (1, 1)]
    assert merge_intervals([(0, 0), (0, 0)]) == [(0, 0)]
    normalized = [(1, 2), (4, 5)]
    normalized_out = merge_intervals(normalized)
    assert normalized_out == normalized
    assert normalized_out is not normalized
    normalized_out.append((9, 9))
    assert normalized == [(1, 2), (4, 5)]
    list_spans = [[5, 7], [1, 3], [2, 6]]
    list_snapshot = [[5, 7], [1, 3], [2, 6]]
    assert merge_intervals(list_spans) == [(1, 7)]
    assert list_spans == list_snapshot


def test_intervals_black_box_validation():
    bad = [
        None, "abc", 5, 1.5, True, {"spans": []},
        {(1, 2)}, (x for x in [(1, 2)]), {1: (1, 2)}, b"ab",
        [(1, 2, 3)], [(1,)], [1, 2], ["ab"],
        [(1, "2")], [("1", 2)], [(1.0, 2)], [(1, 2.5)],
        [(True, 2)], [(1, False)], [(3, 1)], [(-1, -2)],
    ]
    for value in bad:
        assert _rejects(lambda s=value: merge_intervals(s)), repr(value)
''',
}]

_H6_MUTATIONS = [
    {"description": "accept bool endpoints as ints",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return isinstance(value, int)"}]},
    {"description": "accept arbitrary non-int endpoint types",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return True"}]},
    {"description": "accept reversed intervals with start greater than end",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if not _is_int(start) or not _is_int(end) or start > end:",
                "replace": "if not _is_int(start) or not _is_int(end) or False:"}]},
    {"description": "accept non-list and non-tuple spans containers",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if not isinstance(spans, (list, tuple)):",
                "replace": "if False:"}]},
    {"description": "accept three-element span records",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError(\"each span must be a (start, end) pair\")\n        start, end = item",
                "replace": "        if not isinstance(item, (list, tuple)):\n            raise ValueError(\"each span must be a (start, end) pair\")\n        start, end = item[0], item[1]"}]},
    {"description": "skip sorting intervals by start",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "cleaned.sort(key=lambda span: (span[0], span[1]))",
                "replace": "pass"}]},
    {"description": "do not merge touching intervals (strict overlap only)",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if start <= cur_end:",
                "replace": "if start < cur_end:"}]},
    {"description": "never merge overlapping intervals",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if start <= cur_end:",
                "replace": "if False:"}]},
    {"description": "do not extend merged end when a later interval reaches farther",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "merged[-1] = (cur_start, end)",
                "replace": "merged[-1] = (cur_start, cur_end)"}]},
    {"description": "emit list records instead of tuple records",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "cleaned.append((start, end))",
                "replace": "cleaned.append([start, end])"}]},
    {"description": "reverse the input list in place as a side effect",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "cleaned.sort(key=lambda span: (span[0], span[1]))",
                "replace": "cleaned.sort(key=lambda span: (span[0], span[1]))\n    if isinstance(spans, list):\n        spans.reverse()"}]},
    {"description": "return merged intervals in reverse order",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    return merged",
                "replace": "    return list(reversed(merged))"}]},
    {"description": "empty input returns a sentinel interval instead of an empty list",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    if not cleaned:\n        return []",
                "replace": "    if not cleaned:\n        return [(0, 0)]"}]},
    {"description": "reject point intervals where start equals end",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if not _is_int(start) or not _is_int(end) or start > end:",
                "replace": "if not _is_int(start) or not _is_int(end) or start >= end:"}]},
    {"description": "merge intervals separated by a one-unit gap",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "if start <= cur_end:",
                "replace": "if start <= cur_end + 1:"}]},
    {"description": "raise TypeError instead of ValueError for non-list spans container",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    if not isinstance(spans, (list, tuple)):\n        raise ValueError(\"spans must be a list or tuple\")",
                "replace": "    if not isinstance(spans, (list, tuple)):\n        raise TypeError(\"spans must be a list or tuple\")"}]},
    {"description": "raise TypeError instead of ValueError for invalid span item",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError(\"each span must be a (start, end) pair\")",
                "replace": "        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise TypeError(\"each span must be a (start, end) pair\")"}]},
    {"description": "raise TypeError instead of ValueError for invalid span endpoints",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "raise ValueError(\"span endpoints must be ints (not bool) with start <= end\")",
                "replace": "raise TypeError(\"span endpoints must be ints (not bool) with start <= end\")"}]},
    {"description": "return an outer tuple instead of a list",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    return merged",
                "replace": "    return tuple(merged)"}]},
    {"description": "return the input list itself when it is already normalized",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    return merged",
                "replace": "    if isinstance(spans, list) and spans == merged:\n        return spans\n    return merged"}]},
    {"description": "duplicate each non-merged interval append",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "merged.append((start, end))",
                "replace": "merged.append((start, end))\n            merged.append((start, end))"}]},
    {"description": "remove the empty-input guard",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "    if not cleaned:\n        return []",
                "replace": "    if False:\n        return []"}]},
    {"description": "reverse nested list span pairs in place",
     "edits": [{"path": "rangepkg/intervals.py",
                "find": "        cleaned.append((start, end))",
                "replace": "        if isinstance(item, list):\n            item.reverse()\n        cleaned.append((start, end))"}]},
]

_CASES.append({
    "id": "H6_interval_merge",
    "title": "Interval normalization and merging",
    "package": "rangepkg",
    "rel": "rangepkg/intervals.py",
    "target": "rangepkg.intervals:merge_intervals",
    "required_files": ["rangepkg/intervals.py"],
    "spec": [
        "Create rangepkg/intervals.py exposing function merge_intervals(spans).",
        "spans must be a list or tuple of (start, end) pairs, where each endpoint is an int (not bool) and start <= end; otherwise raise ValueError. Inputs are not mutated.",
        "Return a new list of (start, end) tuples sorted by start (then end when starts tie), merging any intervals that overlap or touch when the next start <= current end into (min_start, max_end).",
        "An empty spans sequence returns []; overlapping, nested, duplicate, adjacent, and unsorted input intervals are normalized into disjoint sorted tuples.",
        "Each span item may be a list or tuple of exactly two ints; spans itself must be a list or tuple (sets, generators, mappings and strings are rejected with ValueError). Negative endpoints and point intervals with start == end are valid; validation errors raise ValueError and error message text is not graded.",
        "The returned list is always a newly allocated list (never the same object as an already-normalized input list), and neither the input list nor nested list span pairs are mutated.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h6_intervals.py",
                       "code": _H6_VISIBLE}],
    "gold_files": {"rangepkg/__init__.py": "",
                   "rangepkg/intervals.py": _H6_SRC},
    "gold_contract": _H6_CONTRACT,
    "reference_invariants": [{
        "id": "H6-I1",
        "statement": (
            "merge_intervals(spans) accepts a list or tuple of (start, end) pairs "
            "whose endpoints are ints (not bool) with start <= end and otherwise "
            "raises ValueError; it never mutates its input and returns a new list "
            "of (start, end) tuples sorted by start (then end when starts tie), merging every overlapping or "
            "touching interval where next start <= current end into (min start, "
            "max end); empty input returns []; negative endpoints and point intervals "
            "with start == end are allowed; adjacent, nested and duplicate "
            "intervals are merged; sets, generators and other non-list/tuple "
            "containers are rejected; nested list span pairs remain unmodified "
            "and error message text is not graded."
        ),
        "target": "rangepkg.intervals:merge_intervals",
        "contract_refs": ["merge_intervals"],
        "covers": ["merge_intervals", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H6_GOLD_TESTS,
    "gold_mutations": _H6_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["spans"], ["valueerror"], ["bool", "bools"],
                        ["int", "ints", "integer", "integers"],
                        ["start"], ["end"]]),
        ("merge_sort", [["merge", "merges", "merged", "merging", "overlap",
                         "overlaps", "overlapping", "touch", "touching"],
                        ["sort", "sorts", "sorted", "order", "ordered"],
                        ["list", "tuple", "tuples"]]),
        ("immutability", [["not mutate", "never mutates", "never mutating",
                           "without mutating", "does not mutate", "new list",
                           "unchanged", "input is not mutated"]]),
        ("edge_cases", [["empty"],
                        ["adjacent", "touch", "touching", "overlap",
                         "overlapping", "nested", "duplicate", "duplicates"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "merge_sort": "transformation",
        "immutability": "state_transition",
        "edge_cases": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "rangepkg.intervals",
             "symbol": "merge_intervals"},
            {"op": "raises_includes", "module": "rangepkg.intervals",
             "symbol": "merge_intervals", "exception": "ValueError"},
            {"op": "signature_matches", "module": "rangepkg.intervals",
             "symbol": "merge_intervals",
             "signature": "merge_intervals(spans)"},
        ],
    },
})


# ==========================================================================
# H7: bracket balancing with type matching and nested ordering
# ==========================================================================
_H7_VISIBLE = '''\
from syntaxpkg.balance import brackets_balanced


def test_brackets_balanced_probe():
    assert brackets_balanced("a (b [c] {d}) e") is True
    assert brackets_balanced("(]") is False
    assert brackets_balanced("()") is True
'''

_H7_SRC = '''\
"""Check balanced bracket pairs in text."""

_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {")", "]", "}"}


def brackets_balanced(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    stack = []
    for ch in text:
        if ch in _OPEN:
            stack.append(_OPEN[ch])
        elif ch in _CLOSERS:
            if not stack or stack[-1] != ch:
                return False
            stack.pop()
    return not stack
'''

_H7_INVARIANT_STATEMENT = (
    "brackets_balanced(text) returns exact bool True iff text is a str whose "
    "bracket characters ()[]{} are properly nested and matched by the same "
    "closing bracket type; str subclasses are accepted, it ignores non-bracket "
    "characters including Unicode lookalikes, returns exact bool False when any "
    "bracket is unmatched or misordered, raises ValueError for non-str text, "
    "returns True for an empty string or text with no brackets, and error "
    "message text is not graded."
)

_H7_CONTRACT = {
    "exports": [
        {"module": "syntaxpkg.balance", "symbol": "brackets_balanced",
         "kind": "function", "signature": "brackets_balanced(text)",
         "parameters": {
             "text": "input text to scan; must be a str",
         },
         "returns": "True when brackets are balanced, otherwise False",
         "raises": ["ValueError: when text is not a str"],
         "behavior": [
             "returns True when every bracket character in ()[]{} is properly nested and matched by the same closing bracket type, otherwise returns False",
             "ignores non-bracket characters such as letters, spaces and Unicode lookalike brackets",
             "rejects non-str text with ValueError but accepts str subclasses",
             "returns exact bool True or False (never 0 or 1), returns True for an empty string or text with no brackets, and exception message text is not graded",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H7_GOLD_TESTS = [{
    "name": "test_brackets_balanced_black_box",
    "kind": "property",
    "code": '''\
import itertools

from syntaxpkg.balance import brackets_balanced


def _reference(text):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")]}":
            if not stack or stack.pop() != ch:
                return False
    return not stack


class _StrSub(str):
    pass


def test_brackets_balanced_examples():
    for text in ("", "abc", "()", "()[]{}", "([{}])", "a(b[c]{d})e",
                 "\uff08ab\uff09"):
        assert brackets_balanced(text) is True, text
    for text in (")(", "(]", "[)", "(()", "())", "([)]", "{]", "(((",
                 ")))", "a(b", "a)b", "([{}])]", "}{", "[()"):
        assert brackets_balanced(text) is False, text
    assert brackets_balanced(_StrSub("()")) is True
    assert brackets_balanced("(" * 8 + ")" * 8) is True
    assert brackets_balanced("([{" * 4 + "}])" * 4) is True
    assert brackets_balanced("([{" * 4 + "]})" * 4) is False
    assert brackets_balanced("(" * 8 + ")" * 7) is False
    assert type(brackets_balanced("()")) is bool
    assert type(brackets_balanced("(]")) is bool


def test_brackets_validation():
    for bad in (None, 5, True, 3.5, ["()"], b"()", {"x": 1}):
        try:
            brackets_balanced(bad)
            assert False, repr(bad)
        except ValueError:
            pass


def test_brackets_property_matrix():
    alphabet = "()[]{}ab"
    for n in range(5):
        for chars in itertools.product(alphabet, repeat=n):
            text = "".join(chars)
            assert brackets_balanced(text) is _reference(text), text
''',
}]

_H7_MUTATIONS = [
    {"description": "accept non-str text as input",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str text",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": 'raise ValueError("text must be a str")',
                "replace": 'raise TypeError("text must be a str")'}]},
    {"description": "ignore closing bracket type mismatches when stack is non-empty",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if not stack or stack[-1] != ch:",
                "replace": "if not stack:"}]},
    {"description": "ignore unmatched closing brackets",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if not stack or stack[-1] != ch:\n                return False\n            stack.pop()",
                "replace": "if stack and stack[-1] != ch:\n                return False\n            if stack:\n                stack.pop()"}]},
    {"description": "store opening bracket instead of expected closing bracket",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "stack.append(_OPEN[ch])",
                "replace": "stack.append(ch)"}]},
    {"description": "never pop matched closing brackets",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "stack.pop()",
                "replace": "pass"}]},
    {"description": "ignore leftover unclosed opening brackets",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "return not stack",
                "replace": "return True"}]},
    {"description": "ignore all closing brackets",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "elif ch in _CLOSERS:",
                "replace": "elif False:"}]},
    {"description": "ignore all opening brackets",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if ch in _OPEN:",
                "replace": "if False:"}]},
    {"description": "swap square and round bracket closing expectations",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": '_OPEN = {"(": ")", "[": "]", "{": "}"}',
                "replace": '_OPEN = {"(": "]", "[": ")", "{": "}"}'}]},
    {"description": "clear the whole stack on a matched closing bracket",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "stack.pop()",
                "replace": "stack.clear()"}]},
    {"description": "invert final balance result",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "return not stack",
                "replace": "return bool(stack)"}]},
    {"description": "map curly opening brace to round closing paren",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": '_OPEN = {"(": ")", "[": "]", "{": "}"}',
                "replace": '_OPEN = {"(": ")", "[": "]", "{": ")"}'}]},
    {"description": "ignore closing curly brace",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": '_CLOSERS = {")", "]", "}"}',
                "replace": '_CLOSERS = {")", "]"}'}]},
    {"description": "ignore opening curly brace",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": '_OPEN = {"(": ")", "[": "]", "{": "}"}',
                "replace": '_OPEN = {"(": ")", "[": "]"}'}]},
    {"description": "reject non-bracket characters instead of ignoring them",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "        elif ch in _CLOSERS:\n            if not stack or stack[-1] != ch:\n                return False\n            stack.pop()",
                "replace": "        elif ch in _CLOSERS:\n            if not stack or stack[-1] != ch:\n                return False\n            stack.pop()\n        else:\n            return False"}]},
    {"description": "return False for empty or no-bracket text",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "return not stack",
                "replace": "return not stack and any(ch in \"()[]{}\" for ch in text)"}]},
    {"description": "return integers 1/0 instead of booleans",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "return not stack",
                "replace": "return 1 if not stack else 0"}]},
    {"description": "count matching bracket types only ignoring nesting order",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "    stack = []\n    for ch in text:\n        if ch in _OPEN:\n            stack.append(_OPEN[ch])\n        elif ch in _CLOSERS:\n            if not stack or stack[-1] != ch:\n                return False\n            stack.pop()\n    return not stack",
                "replace": "    for open_ch, close_ch in _OPEN.items():\n        if text.count(open_ch) != text.count(close_ch):\n            return False\n    return True"}]},
    {"description": "track only bracket depth ignoring bracket types",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "    stack = []\n    for ch in text:\n        if ch in _OPEN:\n            stack.append(_OPEN[ch])\n        elif ch in _CLOSERS:\n            if not stack or stack[-1] != ch:\n                return False\n            stack.pop()\n    return not stack",
                "replace": "    depth = 0\n    for ch in text:\n        if ch in _OPEN:\n            depth += 1\n        elif ch in _CLOSERS:\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0"}]},
    {"description": "remove a matching closer from anywhere in the stack instead of the top",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if not stack or stack[-1] != ch:\n                return False\n            stack.pop()",
                "replace": "if not stack or ch not in stack:\n                return False\n            stack.remove(ch)"}]},
    {"description": "reject valid nesting deeper than two levels",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "        if ch in _OPEN:\n            stack.append(_OPEN[ch])",
                "replace": "        if ch in _OPEN:\n            stack.append(_OPEN[ch])\n            if len(stack) > 2:\n                return False"}]},
    {"description": "reject str subclasses by exact type check",
     "edits": [{"path": "syntaxpkg/balance.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
]

_CASES.append({
    "id": "H7_brackets_balanced",
    "title": "Balanced bracket validation with nested type matching",
    "expected_autonomous_status": "satisfied",
    "package": "syntaxpkg",
    "rel": "syntaxpkg/balance.py",
    "target": "syntaxpkg.balance:brackets_balanced",
    "required_files": ["syntaxpkg/balance.py"],
    "spec": [
        "Create syntaxpkg/balance.py exposing function brackets_balanced(text).",
        "text must be a str, otherwise raise ValueError.",
        "Scan text left to right, ignore characters other than ( ) [ ] { }, and return True when every bracket is properly nested and matched by the same closing bracket type; otherwise return False.",
        "An empty string or text containing no bracket characters returns True.",
        "text must be a str instance (str subclasses are accepted; bytes and other non-str values raise ValueError), return values are exact bool True or False, only ASCII ()[]{} count as brackets (Unicode lookalike characters are ignored), and error message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h7_brackets.py",
                       "code": _H7_VISIBLE}],
    "gold_files": {"syntaxpkg/__init__.py": "",
                   "syntaxpkg/balance.py": _H7_SRC},
    "gold_contract": _H7_CONTRACT,
    "reference_invariants": [{
        "id": "H7-I1", "statement": _H7_INVARIANT_STATEMENT,
        "target": "syntaxpkg.balance:brackets_balanced",
        "contract_refs": ["brackets_balanced"],
        "covers": ["brackets_balanced", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H7_GOLD_TESTS,
    "gold_mutations": _H7_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["text"], ["valueerror"],
                        ["str", "string", "non-str"]]),
        ("balanced_pairs", [["()", "( )", "paren", "round", "'('", "')'",
                             "parentheses", "round bracket", "round brackets"],
                            ["[]", "[ ]", "square", "'['", "']'",
                             "square bracket", "square brackets"],
                            ["{}", "{ }", "curly", "brace", "'{'", "'}'",
                             "curly bracket", "curly brackets"],
                            ["nested", "properly nested", "matched by",
                             "matching closing", "matching closer",
                             "same closing", "same type", "stack",
                             "top of the stack", "match", "does not match"]]),
        ("ignore_non_brackets", [["ignored", "ignores", "ignore", "ignoring",
                                  "non-bracket", "non bracket",
                                  "other characters", "other than",
                                  "no effect", "have no effect"]]),
        ("boolean_result", [["true", "returns true"],
                            ["false", "returns false"]]),
        ("edge_cases", [["empty", "''"],
                        ["no brackets", "no bracket",
                         "no bracket characters", "none of the characters",
                         "containing none"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "balanced_pairs": "transformation",
        "ignore_non_brackets": "transformation",
        "boolean_result": "return_contract",
        "edge_cases": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "syntaxpkg.balance",
             "symbol": "brackets_balanced"},
            {"op": "raises_includes", "module": "syntaxpkg.balance",
             "symbol": "brackets_balanced", "exception": "ValueError"},
            {"op": "signature_matches", "module": "syntaxpkg.balance",
             "symbol": "brackets_balanced",
             "signature": "brackets_balanced(text)"},
        ],
    },
})


from design_heldout_extra_cases import EXTRA_CASES as _EXTRA_CASES
from design_heldout_more_a import CASES as _MORE_A_CASES
from design_heldout_more_b import CASES as _MORE_B_CASES
from design_heldout_more_c import CASES as _MORE_C_CASES
from design_heldout_more_d import CASES as _MORE_D_CASES

_CASES.extend(_EXTRA_CASES)
_CASES.extend(_MORE_A_CASES)
_CASES.extend(_MORE_B_CASES)
_CASES.extend(_MORE_C_CASES)
_CASES.extend(_MORE_D_CASES)


def discover_cases() -> list[dict]:
    """Return all held-out design benchmark cases."""
    return [_finalize_case(dict(c)) for c in _CASES]


def public_task(case: dict, *, include_visible_tests: bool = True) -> dict:
    """Build the planner-visible task (never includes gold source/tests).

    In test-blind evaluation mode ``include_visible_tests=False`` withholds
    visible probe paths from the task payload so tests are evaluation-only.
    """
    out = {
        "id": case["id"],
        "title": case["title"],
        "spec": list(case["spec"]),
        "required_files": list(case["required_files"]),
    }
    if include_visible_tests:
        out["visible_test_paths"] = [vt["rel"] for vt in case["visible_tests"]]
    return out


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
