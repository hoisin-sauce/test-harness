"""CPU tests for static runtime/environment guards."""
from __future__ import annotations

from harness.invariant.support import runtime_guards as rg


def test_blocks_direct_time_or_datetime_nondeterminism():
    for code in [
        "import time\ndef test_x():\n    time.sleep(1)\n    assert True\n",
        "from time import sleep\ndef test_x():\n    sleep(0.1)\n    assert True\n",
        "from datetime import datetime\ndef test_x():\n"
        "    assert datetime.now().year > 2000\n",
    ]:
        res = rg.runtime_guard_problems(code, "test_x")
        assert res["ok"] is False, (code, res)
        rules = {x["rule"] for x in res["blocking"]}
        assert any(r in ("nondeterministic_time_use",
                         "nondeterministic_datetime_use") for r in rules)


def test_warns_environment_random_io_and_mutable_globals():
    code = (
        "import os, random\n"
        "CACHE = []\n"
        "def test_x():\n"
        "    assert os.environ.get('X') is None\n"
        "    assert random.randint(1, 2) in (1, 2)\n"
    )
    res = rg.runtime_guard_problems(code, "test_x")
    assert res["ok"] is True
    rules = {x["rule"] for x in res["warnings"]}
    assert "environment_access" in rules
    assert "nondeterministic_random_use" in rules
    assert "module_level_mutable_state" in rules


def test_time_guard_binding_is_scope_aware():
    code = (
        "import time\n"
        "def test_fake():\n"
        "    time = FakeTime()\n"
        "    time.sleep(1)\n"
        "def test_real():\n"
        "    time.sleep(1)\n"
        "def test_other_fake():\n"
        "    timer = Timer()\n"
        "    timer.sleep(1)\n"
    )
    res = rg.runtime_guard_problems(code, "test_x")
    assert not res["ok"]
    assert len(res["blocking"]) == 1
    assert res["blocking"][0]["message"].startswith("direct time.sleep")
    # Module-level reassignment shadows the import for module-scope calls.
    code2 = (
        "import time\n"
        "time = FakeTime()\n"
        "def test_x():\n"
        "    time.sleep(1)\n"
    )
    assert rg.runtime_guard_problems(code2, "test_x")["ok"] is True


def test_allows_injected_clock_and_seeded_local_random(tmp_path):
    code = (
        "import random, time\n"
        "class Clock:\n"
        "    def now(self): return 0\n"
        "def test_x(tmp_path):\n"
        "    rng = random.Random(1)\n"
        "    assert rng.randint(1, 3) >= 1\n"
        "    c = Clock()\n"
        "    assert c.now() == 0\n"
    )
    res = rg.runtime_guard_problems(code, "test_x")
    assert res["ok"] is True, res
    assert not [w for w in res["warnings"]
                if w["rule"] == "nondeterministic_random_use"]
