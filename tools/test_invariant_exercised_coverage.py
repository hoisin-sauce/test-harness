"""CPU regression tests for static exercised export/clause coverage."""
from __future__ import annotations

from harness.invariant.support import exercised_coverage as ec


def _function_contract(extra: dict | None = None) -> dict:
    entry = {
        "module": "pkg.mod", "symbol": "compute", "kind": "function",
        "signature": "compute(x)", "parameters": {"x": "int"},
        "returns": "int", "behavior": ["compute(x) returns x + 1"],
        "raises": ["ValueError: invalid x"],
    }
    if extra:
        entry.update(extra)
    return {"exports": [entry]}


def _box_contract() -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": "Box", "kind": "class",
        "signature": "Box()", "behavior": ["Box holds values"],
        "methods": ["put", "take"],
    }, {
        "module": "pkg.mod", "symbol": "Box._hidden", "kind": "method",
    }, {
        "module": "pkg.mod", "symbol": "LIMIT", "kind": "constant",
        "value": 3,
    }, {
        "module": "pkg.mod", "symbol": "Box.size", "kind": "property",
    }]}


def _test(name: str, code: str, **meta) -> dict:
    out = {"name": name, "code": code}
    out.update(meta)
    return out


def test_untested_public_method_blocks_and_private_noncallable_skipped():
    contract = _box_contract()
    index = ec.build_export_index(contract)
    ids = {rec["id"] for rec in index["exports"]}
    assert ids == {"pkg.mod:Box", "pkg.mod:Box.put", "pkg.mod:Box.take"}
    code = (
        "from pkg.mod import Box\n"
        "def test_box():\n"
        "    box = Box()\n"
        "    box.put(1)\n"
        "    assert box.count == 1\n")
    res = ec.exercised_coverage_problems(
        [_test("test_box", code)], contract)
    assert res["ok"] is False
    missing = [b for b in res["blocking"] if b["rule"] == "unexercised_export"]
    assert [b["export"] for b in missing] == ["pkg.mod:Box.take"]
    assert not any("_hidden" in b.get("export", "") for b in res["blocking"])
    assert not any("LIMIT" in b.get("export", "") for b in res["blocking"])
    assert not any("size" in b.get("export", "") for b in res["blocking"])
    by_id = {rec["id"]: rec for rec in res["exports"]}
    assert by_id["pkg.mod:Box"]["exercised"] is True
    assert by_id["pkg.mod:Box.put"]["exercised"] is True
    assert by_id["pkg.mod:Box.take"]["exercised"] is False


def test_linked_assertion_passes_and_called_unlinked_warns():
    contract = _function_contract()
    linked = _test(
        "test_linked",
        "from pkg.mod import compute\n"
        "def test_linked():\n"
        "    result = compute(2)\n"
        "    assert result == 3\n",
        covers=["pkg.mod:compute", "contract:pkg.mod:compute:behavior:1",
                "contract:pkg.mod:compute:raises:1"],
        intent="compute behavior")
    raises_code = (
        "import pytest\n"
        "from pkg.mod import compute\n"
        "def test_raises():\n"
        "    with pytest.raises(ValueError):\n"
        "        compute('bad')\n")
    res = ec.exercised_coverage_problems(
        [linked, _test("test_raises", raises_code, covers=[
            "pkg.mod:compute", "contract:pkg.mod:compute:raises:1"])],
        contract)
    assert res["ok"] is True, res
    assert res["stats"]["exports_exercised"] == 1
    assert res["stats"]["clauses_missing"] == 0

    unlinked_code = (
        "from pkg.mod import compute\n"
        "def test_unlinked():\n"
        "    compute(2)\n")
    res2 = ec.exercised_coverage_problems(
        [_test("test_unlinked", unlinked_code)], contract)
    assert res2["ok"] is False
    assert any(b["rule"] == "unexercised_export"
               for b in res2["blocking"])
    assert any(w["rule"] == "unlinked_export_call"
               for w in res2["warnings"])
    export = {r["id"]: r for r in res2["exports"]}["pkg.mod:compute"]
    assert export["exercised"] is False
    assert export["unlinked_tests"] == ["test_unlinked"]


def test_metadata_only_claims_fail_and_metadata_gap_warns():
    contract = _function_contract()
    metadata_only = _test(
        "test_metadata_only",
        "def test_metadata_only():\n"
        "    pass\n",
        covers=["pkg.mod:compute", "contract:pkg.mod:compute:behavior:1",
                "contract:pkg.mod:compute:raises:1"],
        intent="claims compute without calling it")
    res = ec.exercised_coverage_problems([metadata_only], contract)
    assert res["ok"] is False
    rules = {b["rule"] for b in res["blocking"]}
    assert {"unexercised_export", "unexercised_clause",
            "unexercised_raises"} <= rules
    assert not any(w["rule"] == "clause_metadata_gap"
                   for w in res["warnings"])

    code = (
        "import pytest\n"
        "from pkg.mod import compute\n"
        "def test_code_only():\n"
        "    assert compute(1) == 2\n"
        "    with pytest.raises(ValueError):\n"
        "        compute('bad')\n")
    res_gap = ec.exercised_coverage_problems(
        [_test("test_code_only", code)], contract)
    assert res_gap["ok"] is True
    assert any(w["rule"] == "clause_metadata_gap"
               for w in res_gap["warnings"])

    annotated = _test(
        "test_code_only", code,
        covers=["pkg.mod:compute", "contract:pkg.mod:compute:behavior:1",
                "contract:pkg.mod:compute:raises:1"],
        intent="contract:pkg.mod:compute:behavior:1 and raises")
    res_ok = ec.exercised_coverage_problems([annotated], contract)
    assert res_ok["ok"] is True
    assert not any(w["rule"] == "clause_metadata_gap"
                   for w in res_ok["warnings"])


def test_raises_clause_requires_raises_context_and_documented_exception():
    contract = _function_contract({
        "behavior": [],
        "raises": ["ValueError: invalid x"],
    })
    positive = _test(
        "test_positive",
        "from pkg.mod import compute\n"
        "def test_positive():\n"
        "    assert compute(1) == 2\n")
    res = ec.exercised_coverage_problems([positive], contract)
    assert res["ok"] is False
    assert any(b["rule"] == "unexercised_raises"
               for b in res["blocking"])

    wrong_exc = _test(
        "test_wrong",
        "import pytest\n"
        "from pkg.mod import compute\n"
        "def test_wrong():\n"
        "    with pytest.raises(TypeError):\n"
        "        compute('bad')\n")
    res_wrong = ec.exercised_coverage_problems([wrong_exc], contract)
    assert res_wrong["ok"] is False
    assert any(b["rule"] == "unexercised_raises"
               for b in res_wrong["blocking"])

    right_exc = _test(
        "test_right",
        "import pytest\n"
        "from pkg.mod import compute\n"
        "def test_right():\n"
        "    with pytest.raises(ValueError):\n"
        "        compute('bad')\n")
    res_ok = ec.exercised_coverage_problems([right_exc], contract)
    assert res_ok["ok"] is True, res_ok

    try_exc = _test(
        "test_try",
        "from pkg.mod import compute\n"
        "def test_try():\n"
        "    try:\n"
        "        compute('bad')\n"
        "    except ValueError:\n"
        "        pass\n")
    res_try = ec.exercised_coverage_problems([try_exc], contract)
    assert res_try["ok"] is True, res_try


def test_aliases_instances_helpers_and_literal_getattr_resolution():
    contract = _box_contract()
    contract["exports"].append({
        "module": "pkg.mod", "symbol": "compute", "kind": "function",
        "signature": "compute(x)", "behavior": ["compute(x) returns x + 1"],
        "raises": ["ValueError: invalid x"],
    })
    code = (
        "import pytest\n"
        "import pkg.mod as m\n"
        "from pkg.mod import compute as fn\n"
        "from pkg.mod import Box as B\n"
        "def _expect_bad(callable_fn):\n"
        "    with pytest.raises(ValueError):\n"
        "        callable_fn('bad')\n"
        "def _put_into(box):\n"
        "    box.put(1)\n"
        "def test_alias():\n"
        "    assert m.compute(1) == 2\n"
        "def test_wrapper():\n"
        "    _expect_bad(fn)\n"
        "def test_getattr():\n"
        "    local = getattr(m, 'compute')\n"
        "    assert local(3) == 4\n"
        "def test_box():\n"
        "    box = B()\n"
        "    _put_into(box)\n"
        "    assert box.take() == 1\n")
    res = ec.exercised_coverage_problems(
        [_test("test_combined", code, covers=[
            "pkg.mod:Box", "pkg.mod:Box.put", "pkg.mod:Box.take",
            "pkg.mod:compute", "contract:pkg.mod:Box:behavior:1",
            "contract:pkg.mod:compute:behavior:1",
            "contract:pkg.mod:compute:raises:1"],
            intent="all exports")], contract)
    assert res["ok"] is True, res
    assert res["stats"]["exports_missing"] == 0


def test_dynamic_getattr_emits_unresolved_warning_not_fake_coverage():
    contract = _function_contract()
    code = (
        "import pkg.mod as m\n"
        "def test_dynamic():\n"
        "    name = 'compute'\n"
        "    local = getattr(m, name)\n"
        "    assert local(1) == 2\n")
    res = ec.exercised_coverage_problems(
        [_test("test_dynamic", code)], contract)
    assert res["ok"] is False
    assert any(w["rule"] == "unresolved_export_call"
               and w.get("reason") == "dynamic_getattr"
               for w in res["warnings"])
    assert any(b["rule"] == "unexercised_export"
               for b in res["blocking"])


def test_clause_mapping_multiple_exports_requires_any_linked_owner():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "behavior": ["f and g agree on valid input"],
    }, {
        "module": "pkg.mod", "symbol": "g", "kind": "function",
    }]}
    index = ec.build_export_index(contract)
    clause = index["clauses"][0]
    assert clause["owners"] == ["pkg.mod:f", "pkg.mod:g"]
    only_f = _test(
        "test_f",
        "from pkg.mod import f\n"
        "def test_f():\n"
        "    assert f(1) == 1\n")
    res = ec.exercised_coverage_problems([only_f], contract)
    assert not any(b["rule"] == "unexercised_clause"
                   for b in res["blocking"])
    assert any(b["rule"] == "unexercised_export"
               and b.get("export") == "pkg.mod:g"
               for b in res["blocking"])
    both = _test(
        "test_both",
        "from pkg.mod import f, g\n"
        "def test_both():\n"
        "    assert f(1) == 1\n"
        "    assert g(1) == 1\n")
    res_both = ec.exercised_coverage_problems([both], contract)
    assert res_both["ok"] is True, res_both


def test_invariant_clause_ids_preserved_and_mapped_by_target_covers_leaf():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Box", "kind": "class",
        "signature": "Box()", "methods": ["put"],
    }]}
    inv = {
        "id": "I1", "target": "pkg.mod:Box", "covers": ["Box"],
        "statement": "Box stores values; put returns None",
    }
    index = ec.build_export_index(contract, invariant=inv)
    clauses = {c["id"]: c for c in index["clauses"]}
    assert "I1:clause:1" in clauses and "I1:clause:2" in clauses
    assert "pkg.mod:Box" in clauses["I1:clause:1"]["owners"]
    assert "pkg.mod:Box.put" in clauses["I1:clause:2"]["owners"]
    code = (
        "from pkg.mod import Box\n"
        "def test_box():\n"
        "    box = Box()\n"
        "    box.put(1)\n"
        "    assert box.size == 1\n")
    res = ec.exercised_coverage_problems(
        [_test("test_box", code, covers=[
            "pkg.mod:Box", "pkg.mod:Box.put",
            "I1:clause:1", "I1:clause:2"])],
        contract, invariant=inv)
    assert {c["id"] for c in res["clauses"]} == {
        "I1:clause:1", "I1:clause:2"}
    assert res["ok"] is True, res


def test_runtime_merge_is_diagnostic_only_and_excludes_baseline_failing():
    contract = _function_contract()
    res = ec.exercised_coverage_problems(
        [_test("test_call", "from pkg.mod import compute\n"
              "def test_call():\n    compute(1)\n")], contract)
    before = [dict(b) for b in res["blocking"]]
    merged = ec.merge_runtime_coverage(
        res,
        per_test_lines={"test_call": [3, 4], "test_bad": [3, 4]},
        export_spans={"pkg.mod:compute": (1, 10)},
        baseline_failing=["test_bad"])
    assert merged is res
    assert merged["blocking"] == before
    assert merged["stats"]["runtime_merged"] is True
    export = {r["id"]: r for r in merged["exports"]}["pkg.mod:compute"]
    assert export["runtime_executed_tests"] == ["test_call"]
    assert merged["runtime_coverage"]["baseline_failing_excluded"] == [
        "test_bad"]
    assert merged["runtime_coverage"]["diagnostic_only"] is True


def test_render_card_contains_required_ids_and_feature_disable_is_deterministic():
    contract = _function_contract()
    index = ec.build_export_index(contract)
    card = ec.render_exercised_coverage_card(index)
    assert "pkg.mod:compute" in card
    assert "contract:pkg.mod:compute:behavior:1" in card
    assert "contract:pkg.mod:compute:raises:1" in card
    assert "REQUIRES RAISES CONTEXT" in card
    assert "metadata alone is not proof" in card.lower()
    assert ec.render_exercised_coverage_card(index) == card

    tests = [_test("test_call", "from pkg.mod import compute\n"
                   "def test_call():\n    assert compute(1) == 2\n")]
    first = ec.exercised_coverage_problems(tests, contract)
    second = ec.exercised_coverage_problems(tests, contract)
    assert first == second
    disabled = ec.exercised_coverage_problems(
        tests, contract, features={"exercised_coverage": False})
    assert disabled["ok"] is True
    assert disabled["blocking"] == []
    assert disabled["stats"]["enabled"] is False
