"""Gold black-box fixture for the invariant production pipeline.

Unlike the earlier white-box fixtures (which inspect/assert against internals),
this fixture's tests interact ONLY through the public API surface described by
the invariant: constructor validation, push, and items.  A suite counts only
when generated tests pass baseline, catch every hand-written mutant, reach the
target, and are classified ``enforced`` with mutation score 1.0.
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it

WINDOW_SRC = '''\
"""Bounded recent-items window."""


class RecentWindow:
    """Keep the most recent ``capacity`` pushed items, oldest first."""

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an int >= 1")
        self.capacity = capacity
        self._items = []

    def push(self, item):
        self._items.append(item)
        if len(self._items) > self.capacity:
            self._items.pop(0)
        return None

    def items(self):
        return list(self._items)
'''

WINDOW_INVARIANT = {
    "id": "GB1",
    "statement": (
        "RecentWindow(capacity) keeps the most recent capacity items: capacity "
        "must be an int (not bool) >= 1 otherwise ValueError is raised; push(item) "
        "appends item, drops the oldest item when the window is full, and returns "
        "None; items() returns a fresh list copy ordered oldest to newest; pushes "
        "beyond capacity never exceed capacity and never mutate earlier snapshots"
    ),
    "target": "queuepkg.window:RecentWindow",
    "covers": ["RecentWindow", "RecentWindow.push", "RecentWindow.items",
               "ValueError"],
}

WINDOW_CODE = '''\
from queuepkg.window import RecentWindow


def _rejects(capacity):
    try:
        RecentWindow(capacity)
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_black_box_push_and_snapshot_copy():
    w = RecentWindow(2)
    assert w.push("a") is None
    assert w.push("b") is None
    snapshot = w.items()
    assert snapshot == ["a", "b"]
    assert w.push("c") is None
    assert w.items() == ["b", "c"]
    assert snapshot == ["a", "b"]
    snapshot.append("tamper")
    assert w.items() == ["b", "c"]


def test_black_box_capacity_validation():
    for bad in (0, -1, True, False, 1.5, "2", None):
        assert _rejects(bad), bad
    assert RecentWindow(1).items() == []
    assert RecentWindow(3).capacity == 3


def test_black_box_repeated_push_bound():
    w = RecentWindow(3)
    for i in range(8):
        assert w.push(i) is None
    assert w.items() == [5, 6, 7]
    assert len(w.items()) == 3
'''

WINDOW_MUTATIONS = [
    {"description": "accept bool capacity",
     "edits": [{"path": "queuepkg/window.py",
                "find": "if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "if not isinstance(capacity, int) or capacity < 1:"}]},
    {"description": "accept zero capacity",
     "edits": [{"path": "queuepkg/window.py",
                "find": "capacity < 1:",
                "replace": "capacity < 0:"}]},
    {"description": "accept float capacity",
     "edits": [{"path": "queuepkg/window.py",
                "find": "if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "if isinstance(capacity, bool) or capacity < 1:"}]},
    {"description": "never evict when over capacity",
     "edits": [{"path": "queuepkg/window.py",
                "find": "        if len(self._items) > self.capacity:\n            self._items.pop(0)",
                "replace": "        pass"}]},
    {"description": "evict newest item instead of oldest",
     "edits": [{"path": "queuepkg/window.py",
                "find": "self._items.pop(0)",
                "replace": "self._items.pop()"}]},
    {"description": "push returns the item instead of None",
     "edits": [{"path": "queuepkg/window.py",
                "find": "            self._items.pop(0)\n        return None",
                "replace": "            self._items.pop(0)\n        return item"}]},
    {"description": "items returns a live alias instead of a copy",
     "edits": [{"path": "queuepkg/window.py",
                "find": "        return list(self._items)",
                "replace": "        return self._items"}]},
    {"description": "items returns reverse order",
     "edits": [{"path": "queuepkg/window.py",
                "find": "        return list(self._items)",
                "replace": "        return list(reversed(self._items))"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_black_box_recent_window_enforced(tmp_path: Path):
    ws = tmp_path / "blackbox_ws"
    (ws / "queuepkg").mkdir(parents=True)
    (ws / "queuepkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "queuepkg" / "window.py").write_text(WINDOW_SRC, encoding="utf-8")
    invs = it.normalize_invariants([WINDOW_INVARIANT])
    payload = {"tests": [{"name": "test_window_black_box",
                          "kind": "positive", "code": WINDOW_CODE}],
               "mutations": WINDOW_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    result = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=5)[0]
    assert result["verdict"] == "enforced", result
    assert result["mutation_score"] == 1.0, [
        m for m in result["mutations"] if not m["caught"]]
    assert result["valid_mutants"] >= 7
    assert all(m["applied"] and m["valid"] and m["caught"]
               for m in result["mutations"]), result["mutations"]
    assert result["coverage"]["target_reached"] is True
    assert result["tests"][0]["baseline"]["ok"] is True


# ==========================================================================
# Black-box fixture 2: integer discount with validation and floor clamp
# ==========================================================================
PRICE_SRC = '''\
"""Integer-cent discount helper."""


def discount_cents(cents, percent, *, minimum=0):
    """Apply an integer percentage discount and clamp at minimum cents."""
    if isinstance(cents, bool) or not isinstance(cents, int) or cents < 0:
        raise ValueError("cents must be an int >= 0")
    if isinstance(percent, bool) or not isinstance(percent, int) or percent < 0 or percent > 100:
        raise ValueError("percent must be an int in 0..100")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
        raise ValueError("minimum must be an int >= 0")
    discounted = cents - (cents * percent // 100)
    return max(minimum, discounted)
'''

PRICE_INVARIANT = {
    "id": "GB2",
    "statement": (
        "discount_cents(cents, percent, *, minimum=0) returns integer cents: "
        "cents must be an int (not bool) >= 0, percent must be an int (not "
        "bool) in 0..100, and minimum must be an int (not bool) >= 0 otherwise "
        "ValueError is raised; discount subtracts floor(cents * percent / 100) "
        "from cents using integer floor division; result is max(minimum, "
        "discounted); default minimum is 0; percent 0 returns cents and percent "
        "100 returns minimum"
    ),
    "target": "pricetag.pricing:discount_cents",
    "covers": ["discount_cents", "ValueError"],
}

PRICE_CODE = '''\
from pricetag.pricing import discount_cents


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_black_box_discount_basic():
    assert discount_cents(1000, 25) == 750
    assert discount_cents(999, 15) == 850
    assert discount_cents(0, 50) == 0
    assert discount_cents(1000, 0) == 1000
    assert isinstance(discount_cents(999, 15), int)


def test_black_box_discount_minimum_clamp():
    assert discount_cents(1000, 100) == 0
    assert discount_cents(1000, 100, minimum=250) == 250
    assert discount_cents(1000, 50, minimum=600) == 600
    assert discount_cents(500, 10, minimum=400) == 450


def test_black_box_discount_invalid_inputs():
    for cents in (-1, True, False, 1.5, "100", None):
        assert _rejects(lambda c=cents: discount_cents(c, 10)), cents
    for percent in (-1, 101, True, False, 1.5, "10", None):
        assert _rejects(lambda p=percent: discount_cents(1000, p)), percent
    for minimum in (-1, True, False, 1.5, "0", None):
        assert _rejects(lambda m=minimum: discount_cents(1000, 10, minimum=m)), minimum


def test_black_box_discount_property_matrix():
    for cents in (0, 1, 99, 100, 999, 10000):
        for percent in (0, 1, 15, 50, 99, 100):
            for minimum in (0, 1, 500):
                expected = max(minimum, cents - (cents * percent // 100))
                assert discount_cents(cents, percent, minimum=minimum) == expected
'''

PRICE_MUTATIONS = [
    {"description": "accept bool cents",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "if isinstance(cents, bool) or not isinstance(cents, int) or cents < 0:",
                "replace": "if not isinstance(cents, int) or cents < 0:"}]},
    {"description": "accept negative cents",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "if isinstance(cents, bool) or not isinstance(cents, int) or cents < 0:",
                "replace": "if isinstance(cents, bool) or not isinstance(cents, int):"}]},
    {"description": "accept percent over 100",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "or percent < 0 or percent > 100:",
                "replace": "or percent < 0:"}]},
    {"description": "accept bool percent",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "if isinstance(percent, bool) or not isinstance(percent, int) or percent < 0 or percent > 100:",
                "replace": "if not isinstance(percent, int) or percent < 0 or percent > 100:"}]},
    {"description": "accept bool minimum",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:",
                "replace": "if not isinstance(minimum, int) or minimum < 0:"}]},
    {"description": "use float division instead of integer floor",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "(cents * percent // 100)",
                "replace": "(cents * percent / 100)"}]},
    {"description": "drop the minimum clamp",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "return max(minimum, discounted)",
                "replace": "return discounted"}]},
    {"description": "clamp with min instead of max",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "return max(minimum, discounted)",
                "replace": "return min(minimum, discounted)"}]},
    {"description": "off-by-one inclusive percent boundary",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "or percent > 100:",
                "replace": "or percent >= 100:"}]},
    {"description": "wrong default minimum",
     "edits": [{"path": "pricetag/pricing.py",
                "find": "*, minimum=0",
                "replace": "*, minimum=1"}]},
]


def test_gold_black_box_discount_cents_enforced(tmp_path: Path):
    ws = tmp_path / "discount_ws"
    (ws / "pricetag").mkdir(parents=True)
    (ws / "pricetag" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pricetag" / "pricing.py").write_text(PRICE_SRC, encoding="utf-8")
    invs = it.normalize_invariants([PRICE_INVARIANT])
    payload = {"tests": [{"name": "test_discount_black_box",
                          "kind": "property", "code": PRICE_CODE}],
               "mutations": PRICE_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    result = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=8)[0]
    assert result["verdict"] == "enforced", result
    assert result["mutation_score"] == 1.0, [
        m for m in result["mutations"] if not m["caught"]]
    assert result["valid_mutants"] >= 8
    assert all(m["applied"] and m["valid"] and m["caught"]
               for m in result["mutations"]), result["mutations"]
    assert result["coverage"]["target_reached"] is True


# ==========================================================================
# Black-box fixture 3: slug normalisation, validation and max-length trim
# ==========================================================================
SLUG_SRC = '''\
"""Slug normalisation helper."""


def slugify(text, *, max_len=None):
    """Lowercase words joined by single hyphens, optionally bounded."""
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1):
        raise ValueError("max_len must be an int >= 1")
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in text)
    parts = [part for part in cleaned.split("-") if part]
    slug = "-".join(parts)
    if max_len is not None and len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug
'''

SLUG_INVARIANT = {
    "id": "GB3",
    "statement": (
        "slugify(text, *, max_len=None) rejects non-str text and max_len that "
        "is not None or an int (not bool) >= 1 with ValueError; it lowercases "
        "text, replaces every run of non-alphanumeric characters with one "
        "hyphen and strips leading/trailing hyphens; when max_len is given it "
        "truncates the slug to at most max_len characters and removes any "
        "trailing hyphen left by truncation; default max_len is None"
    ),
    "target": "textpkg.slug:slugify",
    "covers": ["slugify", "ValueError"],
}

SLUG_CODE = '''\
from textpkg.slug import slugify


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_black_box_slug_normalisation():
    assert slugify("  Hello,   World!  ") == "hello-world"
    assert slugify("A--B___C") == "a-b-c"
    assert slugify("") == ""
    assert slugify("!!!") == ""
    assert slugify("MiXeD 123 Case") == "mixed-123-case"


def test_black_box_slug_max_length():
    assert slugify("alpha beta", max_len=None) == "alpha-beta"
    assert slugify("alpha beta gamma", max_len=10) == "alpha-beta"
    assert slugify("a b c d", max_len=4) == "a-b"
    assert slugify("abcdef", max_len=1) == "a"
    assert slugify("already-fits", max_len=20) == "already-fits"


def test_black_box_slug_invalid_inputs():
    for text in (None, 123, ["a"], {"a": 1}):
        assert _rejects(lambda x=text: slugify(x)), text
    for max_len in (0, -1, True, False, 1.5, "3"):
        assert _rejects(lambda n=max_len: slugify("Hello", max_len=n)), max_len
    assert slugify("Hello", max_len=None) == "hello"
'''

SLUG_MUTATIONS = [
    {"description": "do not lowercase",
     "edits": [{"path": "textpkg/slug.py",
                "find": "cleaned = \"\".join(ch.lower() if ch.isalnum() else \"-\" for ch in text)",
                "replace": "cleaned = \"\".join(ch if ch.isalnum() else \"-\" for ch in text)"}]},
    {"description": "keep punctuation instead of hyphenating",
     "edits": [{"path": "textpkg/slug.py",
                "find": "cleaned = \"\".join(ch.lower() if ch.isalnum() else \"-\" for ch in text)",
                "replace": "cleaned = text.lower()"}]},
    {"description": "keep empty parts so leading/trailing hyphens survive",
     "edits": [{"path": "textpkg/slug.py",
                "find": "parts = [part for part in cleaned.split(\"-\") if part]",
                "replace": "parts = cleaned.split(\"-\")"}]},
    {"description": "never truncate to max_len",
     "edits": [{"path": "textpkg/slug.py",
                "find": "if max_len is not None and len(slug) > max_len:",
                "replace": "if False:"}]},
    {"description": "off-by-one truncation shorter than max_len",
     "edits": [{"path": "textpkg/slug.py",
                "find": "slug = slug[:max_len].rstrip(\"-\")",
                "replace": "slug = slug[:max_len - 1].rstrip(\"-\")"}]},
    {"description": "leave trailing hyphen after truncation",
     "edits": [{"path": "textpkg/slug.py",
                "find": "slug = slug[:max_len].rstrip(\"-\")",
                "replace": "slug = slug[:max_len]"}]},
    {"description": "accept bool max_len",
     "edits": [{"path": "textpkg/slug.py",
                "find": "if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1):",
                "replace": "if max_len is not None and (not isinstance(max_len, int) or max_len < 1):"}]},
    {"description": "accept zero max_len",
     "edits": [{"path": "textpkg/slug.py",
                "find": "or max_len < 1",
                "replace": "or max_len < 0"}]},
    {"description": "accept non-str text",
     "edits": [{"path": "textpkg/slug.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
]


def test_gold_black_box_slugify_enforced(tmp_path: Path):
    ws = tmp_path / "slug_ws"
    (ws / "textpkg").mkdir(parents=True)
    (ws / "textpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "textpkg" / "slug.py").write_text(SLUG_SRC, encoding="utf-8")
    invs = it.normalize_invariants([SLUG_INVARIANT])
    payload = {"tests": [{"name": "test_slug_black_box",
                          "kind": "property", "code": SLUG_CODE}],
               "mutations": SLUG_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    result = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=7)[0]
    assert result["verdict"] == "enforced", result
    assert result["mutation_score"] == 1.0, [
        m for m in result["mutations"] if not m["caught"]]
    assert result["valid_mutants"] >= 7
    assert all(m["applied"] and m["valid"] and m["caught"]
               for m in result["mutations"]), result["mutations"]
    assert result["coverage"]["target_reached"] is True
