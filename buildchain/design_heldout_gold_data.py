"""Grading-only held-out implementation/test/mutation data for design benchmark.

This module contains plain data constants only (no pytest test functions), so
fixtures import grading data instead of pytest collection modules.
"""
from __future__ import annotations

GOLD_DATA = {'H1': {'src': '"""Bounded recent-items window."""\n'
               '\n'
               '\n'
               'class RecentWindow:\n'
               '    """Keep the most recent ``capacity`` pushed items, oldest first."""\n'
               '\n'
               '    def __init__(self, capacity):\n'
               '        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity '
               '< 1:\n'
               '            raise ValueError("capacity must be an int >= 1")\n'
               '        self.capacity = capacity\n'
               '        self._items = []\n'
               '\n'
               '    def push(self, item):\n'
               '        self._items.append(item)\n'
               '        if len(self._items) > self.capacity:\n'
               '            self._items.pop(0)\n'
               '        return None\n'
               '\n'
               '    def items(self):\n'
               '        return list(self._items)\n',
        'invariant': {'id': 'GB1',
                      'statement': 'RecentWindow(capacity) keeps the most recent capacity items: '
                                   'capacity must be an int (not bool) >= 1 otherwise ValueError '
                                   'is raised; push(item) appends item, drops the oldest item when '
                                   'the window is full, and returns None; items() returns a fresh '
                                   'list copy ordered oldest to newest; pushes beyond capacity '
                                   'never exceed capacity and never mutate earlier snapshots; no '
                                   'public capacity attribute is required beyond constructor '
                                   'validation, and exception message text is not graded',
                      'target': 'queuepkg.window:RecentWindow',
                      'covers': ['RecentWindow',
                                 'RecentWindow.push',
                                 'RecentWindow.items',
                                 'ValueError']},
        'code': 'from queuepkg.window import RecentWindow\n'
                '\n'
                '\n'
                'def _rejects(capacity):\n'
                '    try:\n'
                '        RecentWindow(capacity)\n'
                '    except ValueError:\n'
                '        return True\n'
                '    except Exception:\n'
                '        return False\n'
                '    return False\n'
                '\n'
                '\n'
                'def test_black_box_push_and_snapshot_copy():\n'
                '    w = RecentWindow(2)\n'
                '    assert w.push("a") is None\n'
                '    assert w.push("b") is None\n'
                '    snapshot = w.items()\n'
                '    assert snapshot == ["a", "b"]\n'
                '    assert isinstance(snapshot, list)\n'
                '    assert w.push("c") is None\n'
                '    assert w.items() == ["b", "c"]\n'
                '    assert snapshot == ["a", "b"]\n'
                '    snapshot.append("tamper")\n'
                '    assert w.items() == ["b", "c"]\n'
                '    other = RecentWindow(2)\n'
                '    assert other.items() == []\n'
                '    assert w.push("d") is None\n'
                '    assert w.items() == ["c", "d"]\n'
                '    assert other.items() == []\n'
                '\n'
                '\n'
                'def test_black_box_capacity_validation():\n'
                '    for bad in (0, -1, True, False, 1.5, "2", None):\n'
                '        assert _rejects(bad), bad\n'
                '    assert RecentWindow(1).items() == []\n'
                '    assert RecentWindow(capacity=3).items() == []\n'
                '    one = RecentWindow(1)\n'
                '    assert one.push("a") is None\n'
                '    assert one.push("b") is None\n'
                '    assert one.items() == ["b"]\n'
                '    assert isinstance(one.items(), list)\n'
                '\n'
                '\n'
                'def test_black_box_repeated_push_bound():\n'
                '    w = RecentWindow(3)\n'
                '    for i in range(8):\n'
                '        assert w.push(i) is None\n'
                '    assert w.items() == [5, 6, 7]\n'
                '    assert len(w.items()) == 3\n',
        'mutations': [{'description': 'accept bool capacity',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'if isinstance(capacity, bool) or not '
                                          'isinstance(capacity, int) or capacity < 1:',
                                  'replace': 'if not isinstance(capacity, int) or capacity < 1:'}]},
                      {'description': 'accept zero capacity',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'capacity < 1:',
                                  'replace': 'capacity < 0:'}]},
                      {'description': 'accept float capacity',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'if isinstance(capacity, bool) or not '
                                          'isinstance(capacity, int) or capacity < 1:',
                                  'replace': 'if isinstance(capacity, bool) or capacity < 1:'}]},
                      {'description': 'never evict when over capacity',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        if len(self._items) > self.capacity:\n'
                                          '            self._items.pop(0)',
                                  'replace': '        pass'}]},
                      {'description': 'evict newest item instead of oldest',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'self._items.pop(0)',
                                  'replace': 'self._items.pop()'}]},
                      {'description': 'push returns the item instead of None',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '            self._items.pop(0)\n        return None',
                                  'replace': '            self._items.pop(0)\n'
                                             '        return item'}]},
                      {'description': 'items returns a live alias instead of a copy',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        return list(self._items)',
                                  'replace': '        return self._items'}]},
                      {'description': 'items returns reverse order',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        return list(self._items)',
                                  'replace': '        return list(reversed(self._items))'}]},
                      {'description': 'accept negative capacity but reject zero',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'capacity < 1:',
                                  'replace': 'capacity < -1:'}]},
                      {'description': 'reject capacity exactly equal to one',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'capacity < 1:',
                                  'replace': 'capacity <= 1:'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid capacity',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'raise ValueError("capacity must be an int >= 1")',
                                  'replace': 'raise TypeError("capacity must be an int >= 1")'}]},
                      {'description': 'skip eviction when capacity is one',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': 'if len(self._items) > self.capacity:',
                                  'replace': 'if self.capacity > 1 and len(self._items) > '
                                             'self.capacity:'}]},
                      {'description': 'return a sentinel item from items() when the window is '
                                      'empty',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        return list(self._items)',
                                  'replace': '        return list(self._items) or [None]'}]},
                      {'description': 'share one item list across RecentWindow instances',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        self.capacity = capacity\n'
                                          '        self._items = []',
                                  'replace': '        self.capacity = capacity\n'
                                             '        if not hasattr(type(self), "_items"):\n'
                                             '            type(self)._items = []'}]},
                      {'description': 'return a tuple instead of a list from items()',
                       'edits': [{'path': 'queuepkg/window.py',
                                  'find': '        return list(self._items)',
                                  'replace': '        return tuple(self._items)'}]}]},
 'H2': {'src': '"""Integer-cent discount helper."""\n'
               '\n'
               '\n'
               'def discount_cents(cents, percent, *, minimum=0):\n'
               '    """Apply an integer percentage discount and clamp at minimum cents."""\n'
               '    if isinstance(cents, bool) or not isinstance(cents, int) or cents < 0:\n'
               '        raise ValueError("cents must be an int >= 0")\n'
               '    if isinstance(percent, bool) or not isinstance(percent, int) or percent < 0 or '
               'percent > 100:\n'
               '        raise ValueError("percent must be an int in 0..100")\n'
               '    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:\n'
               '        raise ValueError("minimum must be an int >= 0")\n'
               '    discounted = cents - (cents * percent // 100)\n'
               '    return max(minimum, discounted)\n',
        'invariant': {'id': 'GB2',
                      'statement': 'discount_cents(cents, percent, *, minimum=0) returns integer '
                                   'cents: cents must be an int (not bool) >= 0, percent must be '
                                   'an int (not bool) in 0..100, and minimum must be an int (not '
                                   'bool) >= 0 otherwise ValueError is raised; discount subtracts '
                                   'floor(cents * percent / 100) from cents using integer floor '
                                   'division; result is max(minimum, discounted); default minimum '
                                   'is 0; percent 0 returns cents and percent 100 returns minimum; '
                                   'minimum is keyword-only, the result is always an exact int '
                                   '(not bool or float), and exception message text is not graded',
                      'target': 'pricetag.pricing:discount_cents',
                      'covers': ['discount_cents', 'ValueError']},
        'code': 'from pricetag.pricing import discount_cents\n'
                '\n'
                '\n'
                'def _rejects(fn):\n'
                '    try:\n'
                '        fn()\n'
                '    except ValueError:\n'
                '        return True\n'
                '    except Exception:\n'
                '        return False\n'
                '    return False\n'
                '\n'
                '\n'
                'def _rejects_type_error(fn):\n'
                '    try:\n'
                '        fn()\n'
                '    except TypeError:\n'
                '        return True\n'
                '    except Exception:\n'
                '        return False\n'
                '    return False\n'
                '\n'
                '\n'
                'def test_black_box_discount_basic():\n'
                '    assert discount_cents(1000, 25) == 750\n'
                '    assert discount_cents(999, 15) == 850\n'
                '    assert discount_cents(0, 50) == 0\n'
                '    assert discount_cents(1000, 0) == 1000\n'
                '    assert discount_cents(0, 0, minimum=5) == 5\n'
                '    assert type(discount_cents(999, 15)) is int\n'
                '    assert type(discount_cents(1000, 100, minimum=0)) is int\n'
                '    extra = (1000, 10, 250)\n'
                '    assert _rejects_type_error(lambda: discount_cents(*extra))\n'
                '\n'
                '\n'
                'def test_black_box_discount_minimum_clamp():\n'
                '    assert discount_cents(1000, 100) == 0\n'
                '    assert discount_cents(1000, 100, minimum=250) == 250\n'
                '    assert discount_cents(1000, 50, minimum=600) == 600\n'
                '    assert discount_cents(500, 10, minimum=400) == 450\n'
                '    assert discount_cents(1000, 0, minimum=1200) == 1200\n'
                '    assert type(discount_cents(1000, 0, minimum=1200)) is int\n'
                '\n'
                '\n'
                'def test_black_box_discount_invalid_inputs():\n'
                '    for cents in (-1, True, False, 1.5, "100", None):\n'
                '        assert _rejects(lambda c=cents: discount_cents(c, 10)), cents\n'
                '    for percent in (-1, 101, True, False, 1.5, "10", None):\n'
                '        assert _rejects(lambda p=percent: discount_cents(1000, p)), percent\n'
                '    for minimum in (-1, True, False, 1.5, "0", None):\n'
                '        assert _rejects(lambda m=minimum: discount_cents(1000, 10, minimum=m)), '
                'minimum\n'
                '\n'
                '\n'
                'def test_black_box_discount_property_matrix():\n'
                '    for cents in (0, 1, 99, 100, 999, 10000):\n'
                '        for percent in (0, 1, 15, 50, 99, 100):\n'
                '            for minimum in (0, 1, 500):\n'
                '                expected = max(minimum, cents - (cents * percent // 100))\n'
                '                result = discount_cents(cents, percent, minimum=minimum)\n'
                '                assert type(result) is int\n'
                '                assert result == expected\n',
        'mutations': [{'description': 'accept bool cents',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(cents, bool) or not isinstance(cents, '
                                          'int) or cents < 0:',
                                  'replace': 'if not isinstance(cents, int) or cents < 0:'}]},
                      {'description': 'accept negative cents',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(cents, bool) or not isinstance(cents, '
                                          'int) or cents < 0:',
                                  'replace': 'if isinstance(cents, bool) or not isinstance(cents, '
                                             'int):'}]},
                      {'description': 'accept percent over 100',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'or percent < 0 or percent > 100:',
                                  'replace': 'or percent < 0:'}]},
                      {'description': 'accept bool percent',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(percent, bool) or not isinstance(percent, '
                                          'int) or percent < 0 or percent > 100:',
                                  'replace': 'if not isinstance(percent, int) or percent < 0 or '
                                             'percent > 100:'}]},
                      {'description': 'accept bool minimum',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(minimum, bool) or not isinstance(minimum, '
                                          'int) or minimum < 0:',
                                  'replace': 'if not isinstance(minimum, int) or minimum < 0:'}]},
                      {'description': 'use float division instead of integer floor',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': '(cents * percent // 100)',
                                  'replace': '(cents * percent / 100)'}]},
                      {'description': 'drop the minimum clamp',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'return max(minimum, discounted)',
                                  'replace': 'return discounted'}]},
                      {'description': 'clamp with min instead of max',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'return max(minimum, discounted)',
                                  'replace': 'return min(minimum, discounted)'}]},
                      {'description': 'off-by-one inclusive percent boundary',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'or percent > 100:',
                                  'replace': 'or percent >= 100:'}]},
                      {'description': 'wrong default minimum',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': '*, minimum=0',
                                  'replace': '*, minimum=1'}]},
                      {'description': 'accept negative percent',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(percent, bool) or not isinstance(percent, '
                                          'int) or percent < 0 or percent > 100:',
                                  'replace': 'if isinstance(percent, bool) or not '
                                             'isinstance(percent, int) or percent > 100:'}]},
                      {'description': 'accept negative minimum',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(minimum, bool) or not isinstance(minimum, '
                                          'int) or minimum < 0:',
                                  'replace': 'if isinstance(minimum, bool) or not '
                                             'isinstance(minimum, int):'}]},
                      {'description': 'accept bool or float cents after removing int type check',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(cents, bool) or not isinstance(cents, '
                                          'int) or cents < 0:',
                                  'replace': 'if cents < 0:'}]},
                      {'description': 'accept bool or float percent after removing int type check',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(percent, bool) or not isinstance(percent, '
                                          'int) or percent < 0 or percent > 100:',
                                  'replace': 'if percent < 0 or percent > 100:'}]},
                      {'description': 'accept bool or float minimum after removing int type check',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'if isinstance(minimum, bool) or not isinstance(minimum, '
                                          'int) or minimum < 0:',
                                  'replace': 'if minimum < 0:'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid cents',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'raise ValueError("cents must be an int >= 0")',
                                  'replace': 'raise TypeError("cents must be an int >= 0")'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid percent',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'raise ValueError("percent must be an int in 0..100")',
                                  'replace': 'raise TypeError("percent must be an int in '
                                             '0..100")'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid minimum',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'raise ValueError("minimum must be an int >= 0")',
                                  'replace': 'raise TypeError("minimum must be an int >= 0")'}]},
                      {'description': 'allow minimum to be passed positionally by dropping '
                                      'keyword-only marker',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'def discount_cents(cents, percent, *, minimum=0):',
                                  'replace': 'def discount_cents(cents, percent, minimum=0):'}]},
                      {'description': 'compute cents*(100-percent)//100 instead of subtracting '
                                      'floor discount',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'discounted = cents - (cents * percent // 100)',
                                  'replace': 'discounted = cents * (100 - percent) // 100'}]},
                      {'description': 'return a float instead of an int',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': 'return max(minimum, discounted)',
                                  'replace': 'return float(max(minimum, discounted))'}]},
                      {'description': 'skip the minimum clamp when percent is zero',
                       'edits': [{'path': 'pricetag/pricing.py',
                                  'find': '    return max(minimum, discounted)',
                                  'replace': '    if percent == 0:\n'
                                             '        return cents\n'
                                             '    return max(minimum, discounted)'}]}]},
 'H3': {'src': '"""Slug normalisation helper."""\n'
               '\n'
               '\n'
               'def slugify(text, *, max_len=None):\n'
               '    """Lowercase words joined by single hyphens, optionally bounded."""\n'
               '    if not isinstance(text, str):\n'
               '        raise ValueError("text must be a str")\n'
               '    if max_len is not None and (isinstance(max_len, bool) or not '
               'isinstance(max_len, int) or max_len < 1):\n'
               '        raise ValueError("max_len must be an int >= 1")\n'
               '    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in text)\n'
               '    parts = [part for part in cleaned.split("-") if part]\n'
               '    slug = "-".join(parts)\n'
               '    if max_len is not None and len(slug) > max_len:\n'
               '        slug = slug[:max_len].rstrip("-")\n'
               '    return slug\n',
        'invariant': {'id': 'GB3',
                      'statement': 'slugify(text, *, max_len=None) rejects non-str text and '
                                   'max_len that is not None or an int (not bool) >= 1 with '
                                   'ValueError; it lowercases text, replaces every run of '
                                   'non-alphanumeric characters with one hyphen and strips '
                                   'leading/trailing hyphens; when max_len is given it truncates '
                                   'the slug to at most max_len characters and removes any '
                                   'trailing hyphen left by truncation; default max_len is None; '
                                   'alphanumeric uses Python str.isalnum() semantics '
                                   '(Unicode-aware), lowercasing uses str.lower() rather than '
                                   'str.casefold(), and exception message text is not graded',
                      'target': 'textpkg.slug:slugify',
                      'covers': ['slugify', 'ValueError']},
        'code': 'from textpkg.slug import slugify\n'
                '\n'
                '\n'
                'def _rejects(fn):\n'
                '    try:\n'
                '        fn()\n'
                '    except ValueError:\n'
                '        return True\n'
                '    except Exception:\n'
                '        return False\n'
                '    return False\n'
                '\n'
                '\n'
                'def test_black_box_slug_normalisation():\n'
                '    assert slugify("  Hello,   World!  ") == "hello-world"\n'
                '    assert slugify("A--B___C") == "a-b-c"\n'
                '    assert slugify("") == ""\n'
                '    assert slugify("!!!") == ""\n'
                '    assert slugify("MiXeD 123 Case") == "mixed-123-case"\n'
                '    assert slugify("Caf\\u00e9 123") == "caf\\u00e9-123"\n'
                '    assert slugify("Stra\\u00dfe") == "stra\\u00dfe"\n'
                '    assert isinstance(slugify("Hello"), str)\n'
                '\n'
                '\n'
                'def test_black_box_slug_max_length():\n'
                '    assert slugify("alpha beta", max_len=None) == "alpha-beta"\n'
                '    assert slugify("alpha beta gamma", max_len=10) == "alpha-beta"\n'
                '    assert slugify("a b c d", max_len=4) == "a-b"\n'
                '    assert slugify("abcdef", max_len=1) == "a"\n'
                '    assert slugify("already-fits", max_len=20) == "already-fits"\n'
                '    assert slugify("hello", max_len=5) == "hello"\n'
                '    assert slugify("hello", max_len=4) == "hell"\n'
                '    assert slugify("abcde", max_len=4) == "abcd"\n'
                '    assert slugify("ab cd", max_len=3) == "ab"\n'
                '\n'
                '\n'
                'def test_black_box_slug_invalid_inputs():\n'
                '    for text in (None, 123, ["a"], {"a": 1}):\n'
                '        assert _rejects(lambda x=text: slugify(x)), text\n'
                '    for max_len in (0, -1, True, False, 1.5, "3"):\n'
                '        assert _rejects(lambda n=max_len: slugify("Hello", max_len=n)), max_len\n'
                '    assert slugify("Hello", max_len=None) == "hello"\n',
        'mutations': [{'description': 'do not lowercase',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'cleaned = "".join(ch.lower() if ch.isalnum() else "-" '
                                          'for ch in text)',
                                  'replace': 'cleaned = "".join(ch if ch.isalnum() else "-" for ch '
                                             'in text)'}]},
                      {'description': 'keep punctuation instead of hyphenating',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'cleaned = "".join(ch.lower() if ch.isalnum() else "-" '
                                          'for ch in text)',
                                  'replace': 'cleaned = text.lower()'}]},
                      {'description': 'keep empty parts so leading/trailing hyphens survive',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'parts = [part for part in cleaned.split("-") if part]',
                                  'replace': 'parts = cleaned.split("-")'}]},
                      {'description': 'never truncate to max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'if max_len is not None and len(slug) > max_len:',
                                  'replace': 'if False:'}]},
                      {'description': 'off-by-one truncation shorter than max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'slug = slug[:max_len].rstrip("-")',
                                  'replace': 'slug = slug[:max_len - 1].rstrip("-")'}]},
                      {'description': 'leave trailing hyphen after truncation',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'slug = slug[:max_len].rstrip("-")',
                                  'replace': 'slug = slug[:max_len]'}]},
                      {'description': 'accept bool max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'if max_len is not None and (isinstance(max_len, bool) '
                                          'or not isinstance(max_len, int) or max_len < 1):',
                                  'replace': 'if max_len is not None and (not isinstance(max_len, '
                                             'int) or max_len < 1):'}]},
                      {'description': 'accept zero max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'or max_len < 1',
                                  'replace': 'or max_len < 0'}]},
                      {'description': 'accept non-str text',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'if not isinstance(text, str):',
                                  'replace': 'if False:'}]},
                      {'description': 'accept negative max_len but reject zero',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'if max_len is not None and (isinstance(max_len, bool) '
                                          'or not isinstance(max_len, int) or max_len < 1):',
                                  'replace': 'if max_len is not None and (isinstance(max_len, '
                                             'bool) or not isinstance(max_len, int) or max_len == '
                                             '0):'}]},
                      {'description': 'accept float or string max_len by coercing to int',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': '    if max_len is not None and (isinstance(max_len, '
                                          'bool) or not isinstance(max_len, int) or max_len < 1):',
                                  'replace': '    if isinstance(max_len, (float, str)):\n'
                                             '        max_len = int(max_len)\n'
                                             '    if max_len is not None and (isinstance(max_len, '
                                             'bool) or not isinstance(max_len, int) or max_len < '
                                             '1):'}]},
                      {'description': 'raise TypeError instead of ValueError for non-str text',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'raise ValueError("text must be a str")',
                                  'replace': 'raise TypeError("text must be a str")'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'raise ValueError("max_len must be an int >= 1")',
                                  'replace': 'raise TypeError("max_len must be an int >= 1")'}]},
                      {'description': 'default max_len to one instead of None',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'def slugify(text, *, max_len=None):',
                                  'replace': 'def slugify(text, *, max_len=1):'}]},
                      {'description': 'truncate one character longer than max_len',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'slug = slug[:max_len].rstrip("-")',
                                  'replace': 'slug = slug[:max_len + 1].rstrip("-")'}]},
                      {'description': 'return a hyphen sentinel instead of empty string',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': '    return slug',
                                  'replace': '    return slug if slug else "-"'}]},
                      {'description': 'treat non-ASCII letters as non-alphanumeric',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'cleaned = "".join(ch.lower() if ch.isalnum() else "-" '
                                          'for ch in text)',
                                  'replace': 'cleaned = "".join(ch.lower() if ch.isascii() and '
                                             'ch.isalnum() else "-" for ch in text)'}]},
                      {'description': 'casefold instead of lowercase',
                       'edits': [{'path': 'textpkg/slug.py',
                                  'find': 'cleaned = "".join(ch.lower() if ch.isalnum() else "-" '
                                          'for ch in text)',
                                  'replace': 'cleaned = "".join(ch.casefold() if ch.isalnum() else '
                                             '"-" for ch in text)'}]}]},
 'H4': {'src': 'RETRYABLE = {429, 500, 502, 503, 504}\n'
               'BACKOFF = (0.1, 0.2)\n'
               '\n'
               '\n'
               'class SourceError(Exception):\n'
               '    pass\n'
               '\n'
               '\n'
               'class _FakeResp:\n'
               '    def __init__(self, status_code):\n'
               '        self.status_code = status_code\n'
               '\n'
               '\n'
               'def get_with_retries(client, url, *, sleep=lambda s: None, retries=2):\n'
               '    attempts = retries + 1\n'
               '    for attempt in range(attempts):\n'
               '        resp = client.get(url)\n'
               '        if resp.status_code in RETRYABLE:\n'
               '            if attempt < retries:\n'
               '                sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])\n'
               '                continue\n'
               '            raise SourceError(f"retryable failure: {resp.status_code}")\n'
               '        if resp.status_code >= 400:\n'
               '            raise SourceError(f"client error: {resp.status_code}")\n'
               '        return resp\n'
               '    raise SourceError("unreachable")\n',
        'code_a': 'from netpkg.client import BACKOFF, RETRYABLE, SourceError, get_with_retries\n'
                  '\n'
                  '\n'
                  'class Resp:\n'
                  '    def __init__(self, status_code):\n'
                  '        self.status_code = status_code\n'
                  '\n'
                  '\n'
                  'class FakeClient:\n'
                  '    def __init__(self, statuses):\n'
                  '        self.statuses = list(statuses)\n'
                  '        self.calls = []\n'
                  '        self.responses = []\n'
                  '\n'
                  '    def get(self, url):\n'
                  '        self.calls.append(url)\n'
                  '        resp = Resp(self.statuses.pop(0))\n'
                  '        self.responses.append(resp)\n'
                  '        return resp\n'
                  '\n'
                  '\n'
                  'def _run(statuses, retries=2, url="u"):\n'
                  '    sleeps = []\n'
                  '    client = FakeClient(statuses)\n'
                  '    try:\n'
                  '        resp = get_with_retries(client, url, sleep=sleeps.append, '
                  'retries=retries)\n'
                  '        out = ("ok", resp)\n'
                  '    except SourceError:\n'
                  '        out = ("error",)\n'
                  '    return client, sleeps, out\n'
                  '\n'
                  '\n'
                  'def _raises_type_error(fn):\n'
                  '    try:\n'
                  '        fn()\n'
                  '    except TypeError:\n'
                  '        return True\n'
                  '    except Exception:\n'
                  '        return False\n'
                  '    return False\n'
                  '\n'
                  '\n'
                  'def test_success_needs_no_sleep():\n'
                  '    client, sleeps, out = _run([200])\n'
                  '    assert out[0] == "ok"\n'
                  '    assert out[1].status_code == 200\n'
                  '    assert out[1] is client.responses[0]\n'
                  '    assert sleeps == []\n'
                  '    assert client.calls == ["u"]\n'
                  '    for status in (300, 302, 399):\n'
                  '        client2, sleeps2, out2 = _run([status])\n'
                  '        assert out2[0] == "ok", status\n'
                  '        assert out2[1].status_code == status\n'
                  '        assert out2[1] is client2.responses[0]\n'
                  '        assert client2.calls == ["u"]\n'
                  '        assert sleeps2 == []\n'
                  '\n'
                  '\n'
                  'def test_response_identity_and_url_forwarding():\n'
                  '    url = "HTTP://Example.test/A?Q=1"\n'
                  '    client, sleeps, out = _run([200], url=url)\n'
                  '    assert out[0] == "ok"\n'
                  '    assert out[1] is client.responses[0]\n'
                  '    assert client.calls == [url]\n'
                  '    assert sleeps == []\n'
                  '\n'
                  '\n'
                  'def test_retryable_then_success_uses_backoff_sequence():\n'
                  '    client, sleeps, out = _run([429, 503, 200])\n'
                  '    assert out[0] == "ok"\n'
                  '    assert out[1].status_code == 200\n'
                  '    assert out[1] is client.responses[-1]\n'
                  '    assert client.calls == ["u", "u", "u"]\n'
                  '    assert sleeps == [0.1, 0.2]\n'
                  '\n'
                  '\n'
                  'def test_backoff_clamps_at_last_delay():\n'
                  '    client, sleeps, out = _run([500, 500, 500, 200], retries=3)\n'
                  '    assert out[0] == "ok"\n'
                  '    assert out[1] is client.responses[-1]\n'
                  '    assert sleeps == [0.1, 0.2, 0.2]\n'
                  '\n'
                  '\n'
                  'def test_4xx_raises_immediately_without_retry():\n'
                  '    for status in (400, 403, 404, 499):\n'
                  '        client, sleeps, out = _run([status, 200])\n'
                  '        assert out[0] == "error", status\n'
                  '        assert len(client.calls) == 1, (status, client.calls)\n'
                  '        assert sleeps == [], (status, sleeps)\n'
                  '\n'
                  '\n'
                  'def test_non_retryable_5xx_raises_immediately():\n'
                  '    for status in (501, 505, 507, 599, 600):\n'
                  '        client, sleeps, out = _run([status, 200])\n'
                  '        assert out[0] == "error", (status, out)\n'
                  '        assert len(client.calls) == 1, (status, client.calls)\n'
                  '        assert sleeps == [], (status, sleeps)\n'
                  '\n'
                  '\n'
                  'def test_exhausted_retries_raise():\n'
                  '    client, sleeps, out = _run([500, 500, 500], retries=2)\n'
                  '    assert out[0] == "error"\n'
                  '    assert len(client.calls) == 3\n'
                  '    assert sleeps == [0.1, 0.2]\n'
                  '    client2, sleeps2, out2 = _run([500, 500, 500, 200], retries=2)\n'
                  '    assert out2[0] == "error"\n'
                  '    assert len(client2.calls) == 3\n'
                  '    assert sleeps2 == [0.1, 0.2]\n'
                  '\n'
                  '\n'
                  'def test_retries_zero_uses_single_attempt():\n'
                  '    client, sleeps, out = _run([500, 200], retries=0)\n'
                  '    assert out[0] == "error"\n'
                  '    assert len(client.calls) == 1\n'
                  '    assert sleeps == []\n'
                  '    client2, sleeps2, out2 = _run([200], retries=0)\n'
                  '    assert out2[0] == "ok"\n'
                  '    assert len(client2.calls) == 1\n'
                  '    assert sleeps2 == []\n'
                  '\n'
                  '\n'
                  'def test_default_retries_sleep_and_constants():\n'
                  '    client = FakeClient([500, 500, 200])\n'
                  '    sleeps = []\n'
                  '    resp = get_with_retries(client, "u", sleep=sleeps.append)\n'
                  '    assert resp is client.responses[-1]\n'
                  '    assert resp.status_code == 200\n'
                  '    assert len(client.calls) == 3\n'
                  '    assert sleeps == [0.1, 0.2]\n'
                  '    client2 = FakeClient([500, 200])\n'
                  '    resp2 = get_with_retries(client2, "u")\n'
                  '    assert resp2 is client2.responses[-1]\n'
                  '    assert len(client2.calls) == 2\n'
                  '    assert isinstance(RETRYABLE, set)\n'
                  '    assert RETRYABLE == {429, 500, 502, 503, 504}\n'
                  '    assert isinstance(BACKOFF, tuple)\n'
                  '    assert BACKOFF == (0.1, 0.2)\n'
                  '    assert issubclass(SourceError, Exception)\n'
                  '\n'
                  '\n'
                  'def test_keyword_only_signature():\n'
                  '    first = (FakeClient([200]), "u", [], 1)\n'
                  '    second = (FakeClient([200]), "u", None)\n'
                  '    assert _raises_type_error(lambda: get_with_retries(*first))\n'
                  '    assert _raises_type_error(lambda: get_with_retries(*second))\n'
                  '    client = FakeClient([200])\n'
                  '    resp = get_with_retries(client, "u")\n'
                  '    assert resp.status_code == 200\n',
        'code_b': 'from netpkg.client import SourceError, get_with_retries\n'
                  '\n'
                  '\n'
                  'class Resp:\n'
                  '    def __init__(self, status_code):\n'
                  '        self.status_code = status_code\n'
                  '\n'
                  '\n'
                  'class FakeClient:\n'
                  '    def __init__(self, statuses):\n'
                  '        self.statuses = list(statuses)\n'
                  '        self.calls = []\n'
                  '\n'
                  '    def get(self, url):\n'
                  '        self.calls.append(url)\n'
                  '        return Resp(self.statuses.pop(0))\n'
                  '\n'
                  '\n'
                  'def _run(statuses, retries=2):\n'
                  '    sleeps = []\n'
                  '    client = FakeClient(statuses)\n'
                  '    try:\n'
                  '        resp = get_with_retries(client, "u", sleep=sleeps.append, '
                  'retries=retries)\n'
                  '        out = ("ok", resp)\n'
                  '    except SourceError:\n'
                  '        out = ("error",)\n'
                  '    return client, sleeps, out\n'
                  '\n'
                  '\n'
                  'def test_matrix_property():\n'
                  '    sequences = [[200], [429, 200], [500, 500, 200], [502, 503, 504, 200],\n'
                  '                 [400, 200], [404], [500, 500, 500, 500], [302, 200],\n'
                  '                 [501, 200], [505], [507, 200], [599], [300, 200]]\n'
                  '    for retries in (0, 1, 2, 3):\n'
                  '        for statuses in sequences:\n'
                  '            client, sleeps, out = _run(list(statuses), retries)\n'
                  '            prefix = 0\n'
                  '            for s in statuses:\n'
                  '                if s in (429, 500, 502, 503, 504):\n'
                  '                    prefix += 1\n'
                  '                else:\n'
                  '                    break\n'
                  '            first_terminal = statuses[prefix] if prefix < len(statuses) else '
                  'None\n'
                  '            calls = min(prefix + 1, retries + 1)\n'
                  '            expected_sleeps = [0.1, 0.2, 0.2][:calls - 1]\n'
                  '            assert len(client.calls) == calls, (retries, statuses)\n'
                  '            assert sleeps == expected_sleeps, (retries, statuses)\n'
                  '            exhausted = prefix + 1 > retries + 1\n'
                  '            if first_terminal is not None and first_terminal < 400 and not '
                  'exhausted:\n'
                  '                assert out[0] == "ok", (retries, statuses)\n'
                  '                assert out[1].status_code == first_terminal, (retries, '
                  'statuses)\n'
                  '            elif (first_terminal is not None and first_terminal >= 400\n'
                  '                  and first_terminal not in (429, 500, 502, 503, 504)):\n'
                  '                assert out[0] == "error", (retries, statuses)\n'
                  '            else:\n'
                  '                assert out[0] == "error", (retries, statuses)\n',
        'mutations': [{'description': 'retry 4xx as well',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'if resp.status_code in RETRYABLE:',
                                  'replace': 'if resp.status_code >= 400:'}]},
                      {'description': 'never retry',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'if attempt < retries:',
                                  'replace': 'if False:'}]},
                      {'description': 'off-by-one attempt count',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'attempts = retries + 1',
                                  'replace': 'attempts = retries'}]},
                      {'description': 'fixed backoff instead of the sequence',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'BACKOFF[min(attempt, len(BACKOFF) - 1)]',
                                  'replace': 'BACKOFF[0]'}]},
                      {'description': 'unclamped backoff index',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'BACKOFF[min(attempt, len(BACKOFF) - 1)]',
                                  'replace': 'BACKOFF[attempt]'}]},
                      {'description': 'no sleep between retries',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])',
                                  'replace': 'pass'}]},
                      {'description': 'return the last response instead of raising',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'raise SourceError(f"retryable failure: '
                                          '{resp.status_code}")',
                                  'replace': 'return resp'}]},
                      {'description': 'return on 4xx instead of raising',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'raise SourceError(f"client error: {resp.status_code}")',
                                  'replace': 'return resp'}]},
                      {'description': 'treat 3xx as an error',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'if resp.status_code >= 400:',
                                  'replace': 'if resp.status_code >= 300:'}]},
                      {'description': 'only raise on 4xx, silently return non-retryable 5xx',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'if resp.status_code >= 400:',
                                  'replace': 'if 400 <= resp.status_code < 500:'}]},
                      {'description': 'remove 429 from RETRYABLE',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'RETRYABLE = {429, 500, 502, 503, 504}',
                                  'replace': 'RETRYABLE = {500, 502, 503, 504}'}]},
                      {'description': 'add 404 to RETRYABLE',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'RETRYABLE = {429, 500, 502, 503, 504}',
                                  'replace': 'RETRYABLE = {404, 429, 500, 502, 503, 504}'}]},
                      {'description': 'define RETRYABLE as a list instead of a set',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'RETRYABLE = {429, 500, 502, 503, 504}',
                                  'replace': 'RETRYABLE = [429, 500, 502, 503, 504]'}]},
                      {'description': 'change BACKOFF second delay value',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'BACKOFF = (0.1, 0.2)',
                                  'replace': 'BACKOFF = (0.1, 0.3)'}]},
                      {'description': 'define BACKOFF as a list instead of a tuple',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'BACKOFF = (0.1, 0.2)',
                                  'replace': 'BACKOFF = [0.1, 0.2]'}]},
                      {'description': 'make SourceError subclass BaseException instead of '
                                      'Exception',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'class SourceError(Exception):',
                                  'replace': 'class SourceError(BaseException):'}]},
                      {'description': 'allow sleep and retries positionally by dropping '
                                      'keyword-only marker',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'def get_with_retries(client, url, *, sleep=lambda s: '
                                          'None, retries=2):',
                                  'replace': 'def get_with_retries(client, url, sleep=lambda s: '
                                             'None, retries=2):'}]},
                      {'description': 'default retries to one instead of two',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'def get_with_retries(client, url, *, sleep=lambda s: '
                                          'None, retries=2):',
                                  'replace': 'def get_with_retries(client, url, *, sleep=lambda s: '
                                             'None, retries=1):'}]},
                      {'description': 'default sleep to None instead of a no-op callable',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'def get_with_retries(client, url, *, sleep=lambda s: '
                                          'None, retries=2):',
                                  'replace': 'def get_with_retries(client, url, *, sleep=None, '
                                             'retries=2):'}]},
                      {'description': 'use retries+2 attempts instead of retries+1',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'attempts = retries + 1',
                                  'replace': 'attempts = retries + 2'},
                                 {'path': 'netpkg/client.py',
                                  'find': 'if attempt < retries:',
                                  'replace': 'if attempt < retries + 1:'}]},
                      {'description': 'treat retries=0 as one retry',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': '    attempts = retries + 1',
                                  'replace': '    if retries == 0:\n'
                                             '        retries = 1\n'
                                             '    attempts = retries + 1'}]},
                      {'description': 'sleep after the terminal exhausted attempt',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': '            if attempt < retries:\n'
                                          '                sleep(BACKOFF[min(attempt, len(BACKOFF) '
                                          '- 1)])\n'
                                          '                continue\n'
                                          '            raise SourceError(f"retryable failure: '
                                          '{resp.status_code}")',
                                  'replace': '            if attempt < retries:\n'
                                             '                sleep(BACKOFF[min(attempt, '
                                             'len(BACKOFF) - 1)])\n'
                                             '                continue\n'
                                             '            sleep(BACKOFF[min(attempt, len(BACKOFF) '
                                             '- 1)])\n'
                                             '            raise SourceError(f"retryable failure: '
                                             '{resp.status_code}")'}]},
                      {'description': 'return a new response copy instead of the same object',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': '        if resp.status_code >= 400:\n'
                                          '            raise SourceError(f"client error: '
                                          '{resp.status_code}")\n'
                                          '        return resp',
                                  'replace': '        if resp.status_code >= 400:\n'
                                             '            raise SourceError(f"client error: '
                                             '{resp.status_code}")\n'
                                             '        return _FakeResp(resp.status_code)'}]},
                      {'description': 'lowercase the URL before forwarding to client.get',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'resp = client.get(url)',
                                  'replace': 'resp = client.get(url.lower())'}]},
                      {'description': 'treat status 400 as success by raising only above 400',
                       'edits': [{'path': 'netpkg/client.py',
                                  'find': 'if resp.status_code >= 400:',
                                  'replace': 'if resp.status_code > 400:'}]}]},
 'H5': {'src': '"""Fixed-window rate limiter with an injected clock."""\n'
               '\n'
               '\n'
               'class WindowLimiter:\n'
               '    """Fixed-window rate limiter.\n'
               '\n'
               '    Semantics:\n'
               '    - limit must be an int >= 1 and not a bool; window must be an int >= 1 and\n'
               '      not a bool; otherwise ValueError is raised. clock must be callable.\n'
               '    - clock is a zero-argument callable returning the current time in seconds\n'
               '      as an int or float.\n'
               '    - allow(key) computes the window index as int(clock() // window); counts\n'
               '      are tracked per (key, window_index).\n'
               '    - allow(key) returns True and increments that (key, window_index) count when\n'
               '      its count is < limit; otherwise it returns False without incrementing or\n'
               '      consuming quota.\n'
               "    - entering a new window resets that key's count; keys are independent and\n"
               '      old window counts are discarded. A reading exactly at window * index\n'
               '      starts the new window.\n'
               '    - repeated calls in the same window are idempotent: at most limit allows\n'
               '      are granted per key per window.\n'
               '    """\n'
               '\n'
               '    def __init__(self, limit, window, clock):\n'
               '        if isinstance(limit, bool) or not isinstance(limit, int):\n'
               '            raise ValueError("limit must be an int >= 1 and not a bool")\n'
               '        if isinstance(window, bool) or not isinstance(window, int):\n'
               '            raise ValueError("window must be an int >= 1 and not a bool")\n'
               '        if limit < 1:\n'
               '            raise ValueError("limit must be an int >= 1 and not a bool")\n'
               '        if window < 1:\n'
               '            raise ValueError("window must be an int >= 1 and not a bool")\n'
               '        if not callable(clock):\n'
               '            raise ValueError("clock must be callable")\n'
               '        self._limit = limit\n'
               '        self._window = window\n'
               '        self._clock = clock\n'
               '        self._counts = {}\n'
               '\n'
               '    def allow(self, key):\n'
               '        now = self._clock()\n'
               '        index = int(now // self._window)\n'
               '        slot = (key, index)\n'
               '        count = self._counts.get(slot, 0)\n'
               '        if count < self._limit:\n'
               '            self._counts[slot] = count + 1\n'
               '            return True\n'
               '        return False\n',
        'invariant': {'id': 'G12',
                      'statement': 'WindowLimiter(limit, window, clock) is a fixed-window rate '
                                   'limiter: limit and window must be ints >= 1 and not bools, '
                                   'otherwise ValueError is raised, and clock must be a '
                                   'zero-argument callable returning the current time in seconds '
                                   '(int or float); window index is int(clock() // window) and '
                                   'counts are per (key, window_index); allow(key) returns True '
                                   'and increments the count when count < limit, otherwise returns '
                                   'False without incrementing or consuming quota; at most limit '
                                   'allows are granted per key per window; denied calls do not '
                                   "consume quota; entering a new window resets that key's count "
                                   'and a reading exactly at window * index starts the new window; '
                                   'keys are independent; old window counts are discarded; '
                                   'repeated calls in the same window follow the same quota; clock '
                                   'is called exactly once per allow invocation with its reading '
                                   'read fresh on every call (never cached), exceptions from clock '
                                   'propagate unchanged, allow returns an exact bool True or '
                                   'False, and error message text is not graded',
                      'target': 'windowpkg.limiter:WindowLimiter.allow',
                      'covers': ['WindowLimiter', 'WindowLimiter.__init__', 'WindowLimiter.allow']},
        'code_a': 'from windowpkg.limiter import WindowLimiter\n'
                  '\n'
                  '\n'
                  'class Clock:\n'
                  '    def __init__(self, now=0.0):\n'
                  '        self.now = now\n'
                  '\n'
                  '    def __call__(self):\n'
                  '        return self.now\n'
                  '\n'
                  '\n'
                  'def _raises_value_error(fn):\n'
                  '    try:\n'
                  '        fn()\n'
                  '    except ValueError:\n'
                  '        return True\n'
                  '    except Exception:\n'
                  '        return False\n'
                  '    return False\n'
                  '\n'
                  '\n'
                  'def test_allows_up_to_limit_then_denies():\n'
                  '    c = Clock(0)\n'
                  '    lim = WindowLimiter(3, 10, c)\n'
                  '    assert lim.allow("k") is True\n'
                  '    assert lim.allow("k") is True\n'
                  '    assert lim.allow("k") is True\n'
                  '    assert lim.allow("k") is False\n'
                  '    assert lim.allow("k") is False\n'
                  '    c.now = 3.5\n'
                  '    assert lim.allow("k") is False\n'
                  '\n'
                  '\n'
                  'def test_denied_calls_do_not_consume_quota():\n'
                  '    c = Clock(0)\n'
                  '    lim = WindowLimiter(1, 5, c)\n'
                  '    assert lim.allow("a") is True\n'
                  '    assert lim.allow("a") is False\n'
                  '    assert lim.allow("a") is False\n'
                  '    c.now = 5\n'
                  '    assert lim.allow("a") is True\n'
                  '    assert lim.allow("a") is False\n'
                  '    c.now = 10\n'
                  '    assert lim.allow("a") is True\n'
                  '    lim2 = WindowLimiter(2, 5, c)\n'
                  '    assert lim2.allow("b") is True\n'
                  '    assert lim2.allow("b") is True\n'
                  '    assert lim2.allow("b") is False\n'
                  '    assert lim2.allow("b") is False\n'
                  '    assert lim2.allow("b") is False\n'
                  '\n'
                  '\n'
                  'def test_exact_window_boundary_resets():\n'
                  '    c = Clock(0.0)\n'
                  '    lim = WindowLimiter(1, 5, c)\n'
                  '    assert lim.allow("k") is True\n'
                  '    c.now = 4.999\n'
                  '    assert lim.allow("k") is False\n'
                  '    c.now = 5.0\n'
                  '    assert lim.allow("k") is True\n'
                  '    c.now = 5.0\n'
                  '    assert lim.allow("k") is False\n'
                  '    c.now = 9.999\n'
                  '    assert lim.allow("k") is False\n'
                  '    c.now = 10.0\n'
                  '    assert lim.allow("k") is True\n'
                  '\n'
                  '\n'
                  'def test_float_clock_within_window_and_at_integer_boundary():\n'
                  '    c = Clock(0.25)\n'
                  '    lim = WindowLimiter(2, 2, c)\n'
                  '    assert lim.allow("x") is True\n'
                  '    c.now = 1.5\n'
                  '    assert lim.allow("x") is True\n'
                  '    assert lim.allow("x") is False\n'
                  '    c.now = 1.999\n'
                  '    assert lim.allow("x") is False\n'
                  '    c.now = 2.0\n'
                  '    assert lim.allow("x") is True\n'
                  '    c.now = 3.75\n'
                  '    assert lim.allow("x") is True\n'
                  '    assert lim.allow("x") is False\n'
                  '    c.now = 4.0\n'
                  '    assert lim.allow("x") is True\n'
                  '\n'
                  '\n'
                  'def test_keys_are_independent():\n'
                  '    c = Clock(1)\n'
                  '    lim = WindowLimiter(1, 10, c)\n'
                  '    assert lim.allow("a") is True\n'
                  '    assert lim.allow("a") is False\n'
                  '    assert lim.allow("b") is True\n'
                  '    assert lim.allow("b") is False\n'
                  '    assert lim.allow("c") is True\n'
                  '    assert lim.allow("a") is False\n'
                  '    c.now = 11\n'
                  '    assert lim.allow("a") is True\n'
                  '    assert lim.allow("b") is True\n'
                  '    assert lim.allow("c") is True\n'
                  '    assert lim.allow("c") is False\n'
                  '\n'
                  '\n'
                  'def test_counts_reset_across_many_windows():\n'
                  '    c = Clock(0)\n'
                  '    lim = WindowLimiter(2, 3, c)\n'
                  '    for w in range(6):\n'
                  '        c.now = w * 3\n'
                  '        assert lim.allow("k") is True\n'
                  '        assert lim.allow("k") is True\n'
                  '        assert lim.allow("k") is False\n'
                  '        c.now = w * 3 + 2.5\n'
                  '        assert lim.allow("k") is False\n'
                  '\n'
                  '\n'
                  'def test_same_window_repeated_calls_idempotent_and_clock_consulted():\n'
                  '    times = [0.0, 0.0, 4.9, 4.9, 5.0]\n'
                  '    idx = [0]\n'
                  '\n'
                  '    def clock():\n'
                  '        return times[idx[0]]\n'
                  '\n'
                  '    lim = WindowLimiter(2, 5, clock)\n'
                  '    assert lim.allow("q") is True\n'
                  '    idx[0] = 1\n'
                  '    assert lim.allow("q") is True\n'
                  '    assert lim.allow("q") is False\n'
                  '    idx[0] = 2\n'
                  '    assert lim.allow("q") is False\n'
                  '    idx[0] = 3\n'
                  '    assert lim.allow("q") is False\n'
                  '    idx[0] = 4\n'
                  '    assert lim.allow("q") is True\n'
                  '\n'
                  '\n'
                  'def test_clock_invocation_and_exception_propagation():\n'
                  '    calls = []\n'
                  '    times = [0.0, 4.9, 5.0, 9.9]\n'
                  '\n'
                  '    def clock():\n'
                  '        calls.append(1)\n'
                  '        return times[len(calls) - 1]\n'
                  '\n'
                  '    lim = WindowLimiter(1, 5, clock)\n'
                  '    assert lim.allow("k") is True\n'
                  '    assert len(calls) == 1\n'
                  '    assert lim.allow("k") is False\n'
                  '    assert len(calls) == 2\n'
                  '    assert lim.allow("k") is True\n'
                  '    assert len(calls) == 3\n'
                  '    assert lim.allow("k") is False\n'
                  '    assert len(calls) == 4\n'
                  '\n'
                  '    class BoomClock:\n'
                  '        def __call__(self):\n'
                  '            raise RuntimeError("clock failed")\n'
                  '\n'
                  '    lim2 = WindowLimiter(2, 5, BoomClock())\n'
                  '    try:\n'
                  '        lim2.allow("k")\n'
                  '    except RuntimeError:\n'
                  '        pass\n'
                  '    else:\n'
                  '        assert False, "clock exception must propagate"\n'
                  '\n'
                  '\n'
                  'def test_validation_rejects_bad_limit_window_and_clock():\n'
                  '    c = Clock(0)\n'
                  '    for bad in [0, -1, -5, True, False, 1.0, 2.5, "1", None, [1]]:\n'
                  '        assert _raises_value_error(lambda bad=bad: WindowLimiter(bad, 5, c)), '
                  'bad\n'
                  '    for bad in [0, -1, -5, True, False, 1.0, 2.5, "1", None, [2]]:\n'
                  '        assert _raises_value_error(lambda bad=bad: WindowLimiter(2, bad, c)), '
                  'bad\n'
                  '    assert _raises_value_error(lambda: WindowLimiter(2, 5, None))\n'
                  '    assert _raises_value_error(lambda: WindowLimiter(2, 5, 7))\n'
                  '    lim = WindowLimiter(1, 1, c)\n'
                  '    assert lim.allow("ok") is True\n',
        'code_b': 'from windowpkg.limiter import WindowLimiter\n'
                  '\n'
                  '\n'
                  'class Clock:\n'
                  '    def __init__(self, now=0.0):\n'
                  '        self.now = now\n'
                  '\n'
                  '    def __call__(self):\n'
                  '        return self.now\n'
                  '\n'
                  '\n'
                  'class _InvalidConfig(Exception):\n'
                  '    pass\n'
                  '\n'
                  '\n'
                  'class _RefLimiter:\n'
                  '    def __init__(self, limit, window, clock):\n'
                  '        self.limit = limit\n'
                  '        self.window = window\n'
                  '        self.clock = clock\n'
                  '        self.counts = {}\n'
                  '\n'
                  '    def allow(self, key):\n'
                  '        index = int(self.clock() // self.window)\n'
                  '        slot = (key, index)\n'
                  '        count = self.counts.get(slot, 0)\n'
                  '        if count < self.limit:\n'
                  '            self.counts[slot] = count + 1\n'
                  '            return True\n'
                  '        return False\n'
                  '\n'
                  '\n'
                  'def _is_bad_dimension(value):\n'
                  '    return isinstance(value, bool) or not isinstance(value, int) or value < 1\n'
                  '\n'
                  '\n'
                  'def _reference(limit, window, clock):\n'
                  '    if _is_bad_dimension(limit) or _is_bad_dimension(window):\n'
                  '        raise _InvalidConfig\n'
                  '    if not callable(clock):\n'
                  '        raise _InvalidConfig\n'
                  '    return _RefLimiter(limit, window, clock)\n'
                  '\n'
                  '\n'
                  'def _expect_value_error(fn):\n'
                  '    try:\n'
                  '        fn()\n'
                  '    except ValueError:\n'
                  '        return True\n'
                  '    except Exception:\n'
                  '        return False\n'
                  '    return False\n'
                  '\n'
                  '\n'
                  'def test_matrix_matches_reference_over_clock_and_operation_scripts():\n'
                  '    scripts = [\n'
                  '        [],\n'
                  '        [("allow", "a")],\n'
                  '        [("allow", "a"), ("allow", "a"), ("allow", "a")],\n'
                  '        [("allow", "a"), ("allow", "b"), ("allow", "a"), ("allow", "b"),\n'
                  '         ("allow", "a")],\n'
                  '        [("time", 4.999), ("allow", "a"), ("time", 5.0), ("allow", "a"),\n'
                  '         ("time", 5.0), ("allow", "a"), ("time", 9.999), ("allow", "a"),\n'
                  '         ("time", 10.0), ("allow", "a")],\n'
                  '        [("time", 0.25), ("allow", "k"), ("time", 1.5), ("allow", "k"),\n'
                  '         ("time", 1.999), ("allow", "k"), ("time", 2.0), ("allow", "k"),\n'
                  '         ("time", 3.75), ("allow", "k"), ("time", 4.0), ("allow", "k")],\n'
                  '        [("allow", "a"), ("allow", "a"), ("allow", "b"), ("time", 3),\n'
                  '         ("allow", "a"), ("allow", "b"), ("allow", "a"), ("time", 6),\n'
                  '         ("allow", "a"), ("allow", "a"), ("time", 9), ("allow", "a")],\n'
                  '        [("time", 1), ("allow", "x"), ("allow", "y"), ("time", 2),\n'
                  '         ("allow", "x"), ("allow", "x"), ("allow", "y"), ("time", 3),\n'
                  '         ("allow", "x"), ("allow", "y"), ("allow", "x"), ("allow", "y"),\n'
                  '         ("time", 4.5), ("allow", "x"), ("time", 5.0), ("allow", "x"),\n'
                  '         ("allow", "y")],\n'
                  '    ]\n'
                  '    for limit in [1, 2, 3, 4]:\n'
                  '        for window in [1, 2, 3, 5]:\n'
                  '            for script in scripts:\n'
                  '                clock = Clock(0.0)\n'
                  '                lim = WindowLimiter(limit, window, clock)\n'
                  '                ref = _reference(limit, window, clock)\n'
                  '                for op in script:\n'
                  '                    if op[0] == "time":\n'
                  '                        clock.now = op[1]\n'
                  '                    elif op[0] == "allow":\n'
                  '                        got = lim.allow(op[1])\n'
                  '                        expected = ref.allow(op[1])\n'
                  '                        assert isinstance(got, bool), (limit, window, op, got)\n'
                  '                        assert got == expected, (limit, window, script, op,\n'
                  '                                                 got, expected)\n'
                  '                    else:\n'
                  '                        raise AssertionError(("unknown op", op))\n'
                  '\n'
                  '\n'
                  'def test_matrix_invalid_limits_windows_and_clock_raise_value_error():\n'
                  '    clock = Clock(0.0)\n'
                  '    bad_values = [0, -1, -3, True, False, 1.0, 2.5, "2", None, [2], (2,), {}]\n'
                  '    for bad in bad_values:\n'
                  '        assert _expect_value_error(\n'
                  '            lambda bad=bad: WindowLimiter(bad, 3, clock)), ("limit", bad)\n'
                  '        try:\n'
                  '            _reference(bad, 3, clock)\n'
                  '        except _InvalidConfig:\n'
                  '            pass\n'
                  '        else:\n'
                  '            raise AssertionError(("reference accepted invalid limit", bad))\n'
                  '        assert _expect_value_error(\n'
                  '            lambda bad=bad: WindowLimiter(3, bad, clock)), ("window", bad)\n'
                  '        try:\n'
                  '            _reference(3, bad, clock)\n'
                  '        except _InvalidConfig:\n'
                  '            pass\n'
                  '        else:\n'
                  '            raise AssertionError(("reference accepted invalid window", bad))\n'
                  '    for bad_clock in [None, 7, "clock", object()]:\n'
                  '        assert _expect_value_error(\n'
                  '            lambda bad_clock=bad_clock: WindowLimiter(3, 3, bad_clock))\n'
                  '        try:\n'
                  '            _reference(3, 3, bad_clock)\n'
                  '        except _InvalidConfig:\n'
                  '            pass\n'
                  '        else:\n'
                  '            raise AssertionError(("reference accepted bad clock", bad_clock))\n',
        'mutations': [{'description': 'allow at count <= limit (off-by-one grants limit + 1)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if count < self._limit:',
                                  'replace': '        if count <= self._limit:'}]},
                      {'description': 'denied call increments count (consumes next window quota)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if count < self._limit:\n'
                                          '            self._counts[slot] = count + 1\n'
                                          '            return True\n'
                                          '        return False',
                                  'replace': '        if count < self._limit:\n'
                                             '            self._counts[slot] = count + 1\n'
                                             '            return True\n'
                                             '        self._counts[slot] = count + 1\n'
                                             '        next_slot = (key, index + 1)\n'
                                             '        self._counts[next_slot] = '
                                             'self._counts.get(next_slot, 0) + 1\n'
                                             '        return False'}]},
                      {'description': 'shared count across keys (key omitted from slot)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        slot = (key, index)',
                                  'replace': '        slot = index'}]},
                      {'description': 'counts all calls regardless of key (global sum used)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        count = self._counts.get(slot, 0)',
                                  'replace': '        count = sum(self._counts.values())'}]},
                      {'description': 'no reset between windows (counts keyed by key only)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        slot = (key, index)',
                                  'replace': '        slot = (key,)'}]},
                      {'description': 'resets counts on every allow call',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        now = self._clock()',
                                  'replace': '        self._counts = {}\n'
                                             '        now = self._clock()'}]},
                      {'description': 'denied call resets quota (count discarded on denial)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '            return True\n        return False',
                                  'replace': '            return True\n'
                                             '        self._counts.pop(slot, None)\n'
                                             '        return False'}]},
                      {'description': 'window index uses modulo (now % window)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int(now % self._window)'}]},
                      {'description': 'window boundary off-by-one: (now - 1) // window',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int((now - 1) // self._window)'}]},
                      {'description': 'window boundary off-by-one: (now + 1) // window',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int((now + 1) // self._window)'}]},
                      {'description': 'float clock window index rounded up (ceil)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int(-(-now // self._window))'}]},
                      {'description': 'limit 0 accepted',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if limit < 1:',
                                  'replace': '        if limit < 0:'}]},
                      {'description': 'window 0 accepted',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if window < 1:',
                                  'replace': '        if window < 0:'}]},
                      {'description': 'bool accepted as an int limit',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(limit, bool) or not '
                                          'isinstance(limit, int):',
                                  'replace': '        if not isinstance(limit, int):'}]},
                      {'description': 'bool accepted as an int window',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(window, bool) or not '
                                          'isinstance(window, int):',
                                  'replace': '        if not isinstance(window, int):'}]},
                      {'description': 'non-int limit accepted (type check removed)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(limit, bool) or not '
                                          'isinstance(limit, int):',
                                  'replace': '        if False:'}]},
                      {'description': 'non-int window accepted (type check removed)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(window, bool) or not '
                                          'isinstance(window, int):',
                                  'replace': '        if False:'}]},
                      {'description': 'returns inverted booleans (allow denies, deny allows)',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '            return True\n        return False',
                                  'replace': '            return False\n        return True'}]},
                      {'description': 'raises TypeError instead of ValueError for bool/non-int '
                                      'limit',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(limit, bool) or not '
                                          'isinstance(limit, int):\n'
                                          '            raise ValueError("limit must be an int >= 1 '
                                          'and not a bool")',
                                  'replace': '        if isinstance(limit, bool) or not '
                                             'isinstance(limit, int):\n'
                                             '            raise TypeError("limit must be an int >= '
                                             '1 and not a bool")'}]},
                      {'description': 'remove callable clock validation',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if not callable(clock):',
                                  'replace': '        if False:'}]},
                      {'description': 'raise TypeError instead of ValueError for non-callable '
                                      'clock',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if not callable(clock):\n'
                                          '            raise ValueError("clock must be callable")',
                                  'replace': '        if not callable(clock):\n'
                                             '            raise TypeError("clock must be '
                                             'callable")'}]},
                      {'description': 'raise TypeError instead of ValueError for invalid window '
                                      'type',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if isinstance(window, bool) or not '
                                          'isinstance(window, int):\n'
                                          '            raise ValueError("window must be an int >= '
                                          '1 and not a bool")',
                                  'replace': '        if isinstance(window, bool) or not '
                                             'isinstance(window, int):\n'
                                             '            raise TypeError("window must be an int '
                                             '>= 1 and not a bool")'}]},
                      {'description': 'accept negative limit but reject zero',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if limit < 1:',
                                  'replace': '        if limit == 0:'}]},
                      {'description': 'accept negative window but reject zero',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        if window < 1:',
                                  'replace': '        if window == 0:'}]},
                      {'description': 'cache the first clock reading across allow calls',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        now = self._clock()',
                                  'replace': '        if not hasattr(self, "_cached_now"):\n'
                                             '            self._cached_now = self._clock()\n'
                                             '        now = self._cached_now'}]},
                      {'description': 'call clock twice per allow invocation',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        now = self._clock()',
                                  'replace': '        self._clock()\n'
                                             '        now = self._clock()'}]},
                      {'description': 'swallow clock exceptions and return False',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        now = self._clock()',
                                  'replace': '        try:\n'
                                             '            now = self._clock()\n'
                                             '        except Exception:\n'
                                             '            return False'}]},
                      {'description': 'decrement stored count on denied call',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '            return True\n        return False',
                                  'replace': '            return True\n'
                                             '        self._counts[slot] = count - 1\n'
                                             '        return False'}]},
                      {'description': 'compute window index using limit instead of window',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int(now // self._limit)'}]},
                      {'description': 'round window index to nearest instead of floor',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        index = int(now // self._window)',
                                  'replace': '        index = int(round(now / self._window))'}]},
                      {'description': 'return integers 1/0 instead of booleans',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '            return True\n        return False',
                                  'replace': '            return 1\n        return 0'}]},
                      {'description': 'start a new nonzero window with one quota already used',
                       'edits': [{'path': 'windowpkg/limiter.py',
                                  'find': '        count = self._counts.get(slot, 0)',
                                  'replace': '        count = self._counts.get(slot, 0)\n'
                                             '        if slot not in self._counts and index > 0:\n'
                                             '            count = self._limit - 1'}]}]}}
