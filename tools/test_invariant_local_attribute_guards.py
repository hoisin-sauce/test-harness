"""CPU tests for local-class attribute guards in generated tests."""
from __future__ import annotations

import harness.invariant.prompts as prompts
from harness.invariant.support import local_attribute_guards as lag
from harness.invariant.support import public_validator as pv


def _rules(res: dict) -> set[str]:
    return {x.get("rule") for x in (res.get("blocking") or [])}


def _guard(code: str) -> dict:
    return lag.local_attribute_problems(code, "test_case")


def test_generated_test_missing_attribute_is_blocked():
    missing_instance = (
        "class FakeThing:\n"
        "    def __init__(self) -> None:\n"
        "        self.count = 0\n"
        "    def get(self) -> int:\n"
        "        self.count += 1\n"
        "        return self.count\n"
        "def test_case():\n"
        "    thing = FakeThing()\n"
        "    assert len(thing.records) == 1\n"
    )
    res = _guard(missing_instance)
    assert res["ok"] is False
    assert any(x["rule"] == "undefined_attribute_access"
               and "records" in x["message"] for x in res["blocking"])
    # The AST guard path sees the same objective violation.
    assert any("undefined attribute 'records'" in p
               for p in prompts.ast_problems(missing_instance))

    missing_method = (
        "class FakeThing:\n"
        "    def get(self) -> int:\n"
        "        return 1\n"
        "def test_case():\n"
        "    thing = FakeThing()\n"
        "    assert thing.post() == 1\n"
    )
    res = _guard(missing_method)
    assert res["ok"] is False
    assert "undefined_attribute_access" in _rules(res)


def test_defined_inherited_and_assigned_attributes_pass():
    good = (
        "class BaseFake:\n"
        "    base_value = 1\n"
        "class FakeThing(BaseFake):\n"
        "    class_value = 2\n"
        "    def __init__(self) -> None:\n"
        "        self.value = 3\n"
        "    def get(self) -> int:\n"
        "        return self.value + self.base_value + self.class_value\n"
        "def test_case():\n"
        "    thing = FakeThing()\n"
        "    alias = thing\n"
        "    thing.extra = 4\n"
        "    setattr(thing, 'other', 5)\n"
        "    assert alias.get() == 6\n"
        "    assert thing.extra + thing.other == 9\n"
        "    assert FakeThing.class_value == 2\n"
        "    assert isinstance(FakeThing(), FakeThing)\n"
    )
    assert _guard(good)["ok"] is True
    assert not prompts.ast_problems(good)


def test_undefined_class_attribute_and_inline_constructor_are_blocked():
    code = (
        "class FakeThing:\n"
        "    value = 1\n"
        "def test_case():\n"
        "    assert FakeThing.value == 1\n"
        "    assert FakeThing.missing == 2\n"
        "    assert FakeThing().also_missing == 3\n"
    )
    res = _guard(code)
    assert res["ok"] is False
    messages = " ".join(x["message"] for x in res["blocking"])
    assert "missing" in messages and "also_missing" in messages


def test_self_attribute_reads_in_methods_are_checked():
    code = (
        "class FakeThing:\n"
        "    def __init__(self) -> None:\n"
        "        self.value = 1\n"
        "    def get(self) -> int:\n"
        "        return self.value + self.missing\n"
        "def test_case():\n"
        "    assert FakeThing().get() == 1\n"
    )
    res = _guard(code)
    assert res["ok"] is False
    assert any("missing" in x["message"] for x in res["blocking"])


def test_dynamic_or_unknown_local_classes_are_skipped():
    skipped = [
        (
            "class FakeThing(dict):\n"
            "    pass\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    assert thing.keys() == []\n"
        ),
        (
            "class FakeThing:\n"
            "    def __getattr__(self, name):\n"
            "        return 1\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    assert thing.anything == 1\n"
        ),
        (
            "class FakeThing:\n"
            "    def __init__(self):\n"
            "        setattr(self, 'value', 1)\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    assert thing.value == 1\n"
        ),
        (
            "class FakeThing:\n"
            "    pass\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    setattr(thing, name, 1)\n"
            "    assert thing.value == 1\n"
        ),
        (
            "class FakeThing:\n"
            "    pass\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    thing.__dict__['value'] = 1\n"
            "    assert thing.value == 1\n"
        ),
        (
            "@decorate\n"
            "class FakeThing:\n"
            "    pass\n"
            "def test_case():\n"
            "    thing = FakeThing()\n"
            "    assert thing.value == 1\n"
        ),
        (
            "class FakeThing:\n"
            "    pass\n"
            "def test_case():\n"
            "    def make():\n"
            "        return FakeThing()\n"
            "    thing = make()\n"
            "    assert thing.value == 1\n"
        ),
    ]
    for code in skipped:
        assert _guard(code)["ok"] is True, code


def test_public_validator_wires_undefined_attribute_guard():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "value"},
        "returns": "int", "raises": [], "behavior": [],
    }]}
    bad = (
        "from pkg.mod import f\n"
        "class FakeThing:\n"
        "    def __init__(self) -> None:\n"
        "        self.value = 1\n"
        "def test_case():\n"
        "    thing = FakeThing()\n"
        "    assert f(thing.value) == 1\n"
        "    assert len(thing.records) == 1\n"
    )
    res = pv.validate_public_tests(
        [{"name": "test_case", "code": bad}], contract=contract,
        invariants=[], features={})
    assert res["ok"] is False
    assert res["local_attribute_guards"]["ok"] is False
    assert any(x["rule"] == "undefined_attribute_access"
               for x in res["blocking"])
    assert not any(x["rule"] == "ast_guard"
                   and "undefined attribute 'records'" in x["message"]
                   for x in res["blocking"])

    good = (
        "from pkg.mod import f\n"
        "class FakeThing:\n"
        "    def __init__(self) -> None:\n"
        "        self.value = 1\n"
        "def test_case():\n"
        "    thing = FakeThing()\n"
        "    assert f(thing.value) == 1\n"
    )
    res_good = pv.validate_public_tests(
        [{"name": "test_case", "code": good}], contract=contract,
        invariants=[], features={})
    assert res_good["local_attribute_guards"]["ok"] is True


def test_alias_attribute_and_dynamic_state_propagation():
    good = (
        "class FakeThing:\n"
        "    def __init__(self) -> None:\n"
        "        self.value = 1\n"
        "def test_case():\n"
        "    c = FakeThing()\n"
        "    alias = c\n"
        "    c.extra = 2\n"
        "    assert alias.extra == 2\n"
        "    chained = alias\n"
        "    assert chained.extra == 2\n"
        "    other = FakeThing()\n"
        "    other_alias = other\n"
        "    setattr(other, 'tag', 3)\n"
        "    assert other_alias.tag == 3\n"
        "    late = FakeThing()\n"
        "    setattr(late, 'late_tag', 4)\n"
        "    late_alias = late\n"
        "    assert late_alias.late_tag == 4\n"
    )
    res = _guard(good)
    assert res["ok"] is True, res
    dynamic = (
        "class FakeThing:\n"
        "    pass\n"
        "def test_case():\n"
        "    c = FakeThing()\n"
        "    alias = c\n"
        "    setattr(c, dynamic_name, 5)\n"
        "    assert alias.anything == 5\n"
    )
    assert _guard(dynamic)["ok"] is True, _guard(dynamic)
    distinct = (
        "class FakeThing:\n"
        "    pass\n"
        "def test_case():\n"
        "    a = FakeThing()\n"
        "    b = FakeThing()\n"
        "    a.extra = 2\n"
        "    assert b.extra == 2\n"
    )
    assert _guard(distinct)["ok"] is False
    missing = (
        "class FakeThing:\n"
        "    pass\n"
        "def test_case():\n"
        "    c = FakeThing()\n"
        "    alias = c\n"
        "    assert alias.missing == 1\n"
    )
    res = _guard(missing)
    assert res["ok"] is False
    assert any("missing" in item["message"] for item in res["blocking"])
