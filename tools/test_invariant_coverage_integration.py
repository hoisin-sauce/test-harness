"""CPU integration tests for Phase 2 public-validation gates and obligations."""
from __future__ import annotations

from harness.invariant.support import case_obligations as co
from harness.invariant.support import contract_card
from harness.invariant.support import gate_policy as gp
from harness.invariant.support import public_validator as pv
from harness.invariant.support import test_sizing as ts


def _contract(params: dict, *, signature: str = "f(x)",
              raises: list | None = None, behavior: list | None = None,
              returns: str = "int") -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": signature, "parameters": params, "returns": returns,
        "raises": raises if raises is not None else [],
        "behavior": behavior or [], "contract_refs": [],
    }]}


def _inv(statement: str) -> dict:
    return {"id": "I1", "statement": statement,
            "target": "pkg.mod:f", "covers": ["f"]}


def _tests(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "code": code}]


def _rules(items: object) -> set[str]:
    return {str(item.get("rule") or "") for item in items or []
            if isinstance(item, dict)}


def _validate(code: str, contract: dict, inv: dict, **kwargs) -> dict:
    return pv.validate_public_tests(
        _tests(code), contract=contract, invariant=inv,
        invariants=[inv], **kwargs)


def _synthetic_case() -> dict:
    """Generic self-contained case for blind run_case integration checks."""
    return {
        "id": "synthetic_scaling_case",
        "title": "Synthetic pure scaling helper",
        "package": "sampleops",
        "rel": "sampleops/ops.py",
        "target": "sampleops.ops:twice",
        "required_files": ["sampleops/ops.py"],
        "spec": [
            "Create sampleops/ops.py exposing function twice(x).",
            "twice(x) returns twice x for every int x.",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_twice.py",
            "code": ("from sampleops.ops import twice\n\n\n"
                     "def test_twice_probe():\n"
                     "    assert twice(3) == 6\n"),
        }],
        "gold_files": {
            "sampleops/__init__.py": "",
            "sampleops/ops.py": "def twice(x):\n    return x * 2\n",
        },
        "gold_contract": {"exports": [{
            "module": "sampleops.ops", "symbol": "twice", "kind": "function",
            "signature": "twice(x)", "parameters": {"x": "int input value"},
            "returns": "int twice x", "raises": [],
            "behavior": ["returns twice x for every int x"],
            "testability": "pure in-memory function",
        }], "testability": ["pure in-memory function; no I/O"]},
        "reference_invariants": [{
            "id": "I1", "statement": "twice(x) returns twice x for every int x",
            "target": "sampleops.ops:twice", "contract_refs": ["twice"],
            "covers": ["twice"], "oracle": "relation",
        }],
        "gold_tests": [{
            "name": "test_twice_values", "kind": "property",
            "covers": ["I1:clause:1", "I1:hint:idempotence"],
            "code": ("from sampleops.ops import twice\n\n"
                     "def test_twice_values():\n"
                     "    assert twice(3) == 6\n"
                     "    assert twice(-2) == -4\n"
                     "    assert twice(twice(1)) == 4\n"),
        }],
        "clauses": [{"id": "c1",
                     "all_of": [["twice"], ["int"], ["x"]]}],
        "gold_mutations": [
            {"description": "triple instead of double",
             "edits": [{"path": "sampleops/ops.py", "find": "x * 2",
                        "replace": "x * 3"}]},
        ],
    }


def test_blind_run_case_does_not_rerun_sizing_without_contract(
        tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for p in (str(root / "tools"), str(root / "buildchain")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import design_heldout_bench as dh
    case = _synthetic_case()
    monkeypatch.delenv("DESIGN_HELDOUT_TEST_AUDIT", raising=False)
    monkeypatch.delenv("DESIGN_HELDOUT_INVARIANT_FEATURES", raising=False)
    monkeypatch.delenv("DESIGN_HELDOUT_INVARIANT_RECOVERY", raising=False)
    orig = dh.sizing_mod.check_test_sizing
    seen_contracts = []

    def spy(tests, invs, **kw):
        seen_contracts.append(kw.get("contract"))
        if kw.get("contract") is None:
            raise AssertionError("blind run re-ran sizing without contract")
        return orig(tests, invs, **kw)

    monkeypatch.setattr(dh.sizing_mod, "check_test_sizing", spy)
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case), evaluation_mode="blind",
        min_mutation_score=0.5, min_valid_mutants=1,
        run_root=tmp_path / "blind_sizing")
    assert report["pass"] is True, report.get("failure_class")
    assert seen_contracts and all(c is not None for c in seen_contracts)


def test_exercised_export_and_clause_block_through_public_validator():
    contract = _contract({"x": "int"}, behavior=["f(x) returns x"])
    inv = _inv("f(x) returns x")
    missing = _validate(
        "def test_case():\n    value = 2\n    assert value == 2\n",
        contract, inv)
    assert missing["ok"] is False
    assert {"unexercised_export", "unexercised_clause"} <= _rules(
        missing["blocking"])
    assert missing["exercised_coverage"]["ok"] is False
    for key in ("negative_isolation", "partition_coverage",
                "exercised_coverage"):
        assert key in missing
        assert isinstance(missing[key], dict)

    metadata_only = pv.validate_public_tests(
        [{"name": "test_case", "covers": ["pkg.mod:f"],
          "intent": "contract:pkg.mod:f:behavior:1",
          "code": "def test_case():\n    value = 2\n    assert value == 2\n"}],
        contract=contract, invariant=inv, invariants=[inv])
    assert "unexercised_export" in _rules(metadata_only["blocking"])

    present = _validate(
        "from pkg.mod import f\n"
        "def test_case():\n    assert f(1) == 1\n", contract, inv)
    assert present["ok"] is True, present["blocking"]
    assert present["exercised_coverage"]["ok"] is True


def test_masked_validation_negative_blocks_and_feature_disables_it():
    contract = _contract(
        {"items": "a list of pairs (a, b) of strings"},
        signature="f(items)", raises=["ValueError: invalid input"])
    inv = _inv("f(items) validates items")
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def test_positive():\n"
        "    assert f([('a', 'b')])\n"
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        f([(1, 2, 3)])\n"
    )
    res = _validate(code, contract, inv)
    assert res["ok"] is False
    assert "masked_negative" in _rules(res["blocking"])
    assert res["negative_isolation"]["ok"] is False
    masked = [item for item in res["blocking"]
              if isinstance(item, dict) and item.get("rule") ==
              "masked_negative"]
    assert masked and masked[0].get("suggested_mutation", {}).get("validated")
    assert gp.is_hard_blocker(masked[0]) is True

    disabled = _validate(
        code, contract, inv, features={"negative_isolation": False})
    assert "masked_negative" not in _rules(disabled["blocking"])
    assert disabled["negative_isolation"]["blocking"] == []
    assert disabled["negative_isolation"]["ok"] is True


def test_explicit_false_feature_flags_disable_gates_with_invariant(
        monkeypatch):
    contract = _contract({"x": "int"}, behavior=["f(x) returns x"])
    inv = _inv("f(x) returns x")
    code = "from pkg.mod import f\ndef test_case():\n    assert f(1) == 1\n"
    calls: list[str] = []

    def boom(name):
        def _inner(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must be disabled")
        return _inner

    monkeypatch.setattr(pv.negative_isolation, "negative_isolation_problems",
                        boom("negative"))
    monkeypatch.setattr(pv.partition_templates, "partition_coverage_problems",
                        boom("partition"))
    monkeypatch.setattr(pv.exercised_coverage, "exercised_coverage_problems",
                        boom("exercised"))
    disabled = _validate(
        code, contract, inv,
        features={"negative_isolation": False, "partition_coverage": False,
                  "exercised_coverage": False})
    assert disabled["ok"] is True, disabled["blocking"]
    assert calls == []
    assert disabled["negative_isolation"]["blocking"] == []
    assert disabled["partition_coverage"]["stats"]["disabled"] is True
    assert disabled["exercised_coverage"]["stats"]["enabled"] is False

    disabled_preflight = _validate(
        code, contract, inv,
        features={"preflight": False, "preflight_oracle": False,
                  "validation_grounding": False, "parametrize_schema": False,
                  "negative_isolation": False, "partition_coverage": False,
                  "exercised_coverage": False})
    assert disabled_preflight["preflight"]["blocking"] == []
    assert disabled_preflight["preflight"]["warnings"] == []
    assert disabled_preflight["preflight"]["stats"]["enabled"] is False
    assert disabled_preflight["preflight"]["stats"]["schema"]["enabled"] \
        is False


def test_preflight_subgate_false_flags_respected_with_invariant():
    contract = _contract(
        {"x": "str of ASCII digits 0-9 with length at most 4"},
        raises=["ValueError"])
    inv = _inv("f(x) returns a list")
    valid_code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('x', ['123'])\n"
        "def test_case(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(x)\n"
    )
    res = _validate(valid_code, contract, inv)
    assert "ungrounded_exception_row" in _rules(res["preflight"]["blocking"])
    disabled = _validate(
        valid_code, contract, inv,
        features={"validation_grounding": False})
    assert "ungrounded_exception_row" not in _rules(
        disabled["preflight"]["blocking"])
    assert disabled["preflight"]["stats"]["validation_grounding"]["enabled"] \
        is False


def test_fixed_format_partition_obligation_blocks_and_passes():
    pattern = "[A-Z]{2}-[0-9]{3}"
    contract = _contract(
        {"code": f"str in format `{pattern}`"},
        signature="f(code)", raises=["ValueError: invalid input"])
    inv = _inv("f(code) validates code format")
    missing_code = (
        "from pkg.mod import f\n"
        "def test_ok():\n"
        "    assert f('AA-111') == 1\n"
    )
    missing = _validate(missing_code, contract, inv)
    assert missing["ok"] is False
    assert "missing_partition_obligation" in _rules(missing["blocking"])
    assert missing["partition_coverage"]["ok"] is False
    partition_block = [item for item in missing["blocking"]
                       if isinstance(item, dict) and item.get("rule") ==
                       "missing_partition_obligation"]
    assert partition_block[0]["hard_blocking"] is True
    assert gp.is_hard_blocker(partition_block[0]) is True
    assert "missing_case_obligation" not in _rules(missing["blocking"])

    good_code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('code', ['AA:111', 'AA111-'])\n"
        "def test_bad(code):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(code)\n"
    )
    good = _validate(good_code, contract, inv)
    assert good["ok"] is True, good["blocking"]
    assert good["partition_coverage"]["ok"] is True

    disabled = _validate(
        good_code, contract, inv, features={"partition_coverage": False})
    assert disabled["ok"] is True, disabled["blocking"]
    assert disabled["partition_coverage"]["stats"]["disabled"] is True
    assert "partition_obligation_warning" not in _rules(
        disabled["warnings"])


def test_aggregate_and_graph_partition_obligations_are_advisory():
    agg_statement = (
        "f(entries) sums the values and returns a mapping; the 'acc' key "
        "is retained even when the sum is zero and negative values cancel "
        "positive ones")
    agg_contract = _contract(
        {"entries": "list of int values"}, signature="f(entries)",
        returns="dict")
    agg_inv = _inv(agg_statement)
    agg_missing = _validate(
        "from pkg.mod import f\n"
        "def test_acc():\n"
        "    result = f([2, 3])\n"
        "    assert result['acc'] == 5\n",
        agg_contract, agg_inv)
    assert agg_missing["partition_coverage"]["ok"] is True
    assert "partition_obligation_warning" in _rules(
        agg_missing["warnings"])
    assert "missing_partition_obligation" not in _rules(
        agg_missing["blocking"])
    assert not any("missing_case_obligation" == x.get("rule")
                   and "partition:" in str(x.get("obligation_id") or "")
                   for x in agg_missing["blocking"] if isinstance(x, dict))
    agg_good = _validate(
        "from pkg.mod import f\n"
        "def test_zero():\n"
        "    result = f([5, -5])\n"
        "    assert result['acc'] == 0\n",
        agg_contract, agg_inv)
    assert agg_good["partition_coverage"]["ok"] is True
    assert agg_good["partition_coverage"]["warnings"] == []

    graph_statement = (
        "f(pairs) returns an ordering where each pair (a, b) means a "
        "precedes b and dependencies are ordered before dependents")
    graph_contract = _contract(
        {"pairs": "list or tuple of (a, b) pairs with str endpoints"},
        signature="f(pairs)", returns="list")
    graph_inv = _inv(graph_statement)
    graph_missing = _validate(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    result = f([('a', 'b')])\n"
        "    assert isinstance(result, list)\n",
        graph_contract, graph_inv)
    assert graph_missing["partition_coverage"]["ok"] is True
    assert "partition_obligation_warning" in _rules(
        graph_missing["warnings"])
    assert "missing_partition_obligation" not in _rules(
        graph_missing["blocking"])
    graph_good = _validate(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('b', 'c')]\n"
        "    result = f(edges)\n"
        "    assert result.index('a') < result.index('b')\n",
        graph_contract, graph_inv)
    assert graph_good["partition_coverage"]["ok"] is True
    assert graph_good["partition_coverage"]["warnings"] == []


def test_partition_ambiguity_is_warning_not_block():
    contract = _contract(
        {"text": "str; equality compares exact characters"},
        signature="f(text)", raises=[])
    inv = _inv("f(text) compares exact characters in text")
    res = _validate(
        "from pkg.mod import f\n"
        "def test_hit():\n"
        "    assert f('ab') == 2\n",
        contract, inv)
    assert res["ok"] is True, res["blocking"]
    assert res["partition_coverage"]["ok"] is True
    assert "partition_obligation_warning" in _rules(res["warnings"])
    assert not any(rule.startswith("missing_partition")
                   for rule in _rules(res["blocking"]))
    warning = [item for item in res["warnings"]
               if isinstance(item, dict) and item.get("rule") ==
               "partition_obligation_warning"]
    assert warning
    assert gp.is_hard_blocker(warning[0]) is False


def test_feature_flags_disable_exercised_coverage_and_legacy_is_unchanged():
    contract = _contract({"x": "int"}, behavior=["f(x) returns x"])
    inv = _inv("f(x) returns x")
    code = "def test_case():\n    value = 2\n    assert value == 2\n"
    disabled = _validate(
        code, contract, inv, features={"exercised_coverage": False})
    assert disabled["ok"] is True, disabled["blocking"]
    assert disabled["exercised_coverage"]["stats"]["enabled"] is False

    legacy = pv.validate_public_tests(
        _tests("def test_legacy():\n    assert add(1, 2) == 3\n"))
    assert legacy["ok"] is True, legacy["blocking"]
    for key in ("negative_isolation", "partition_coverage",
                "exercised_coverage"):
        assert key in legacy
        assert legacy[key] is None
    contract_only = pv.validate_public_tests(
        _tests(code), contract=contract, invariants=[])
    assert contract_only["ok"] is True, contract_only["blocking"]


def test_single_candidate_precheck_not_rejected_by_suite_gates():
    contract = _contract(
        {"code": "str in format `[A-Z]{2}-[0-9]{3}`"},
        signature="f(code)", raises=["ValueError: invalid input"])
    inv = _inv("f(code) validates code format")
    code = (
        "from pkg.mod import f\n"
        "def test_ok():\n"
        "    assert f('AA-111') == 1\n"
    )
    res = _validate(
        code, contract, inv,
        features={"case_coverage": False, "conformance": False,
                  "sizing": False})
    assert res["ok"] is True, res["blocking"]
    assert res["partition_coverage"] is None
    assert res["negative_isolation"] is None
    assert res["exercised_coverage"] is None
    assert "missing_partition_obligation" not in _rules(res["blocking"])


def test_case_obligations_card_and_sizing_include_partition_obligations():
    contract = _contract(
        {"code": "str in format `[A-Z]{2}-[0-9]{3}`"},
        signature="f(code)", raises=["ValueError: invalid input"])
    inv = _inv("f(code) validates code format")
    obligations = co.derive_case_obligations(contract, inv)
    partition = [ob for ob in obligations
                 if str(ob.get("kind") or "") == "partition"]
    assert partition
    assert len({ob["id"] for ob in obligations}) == len(obligations)
    assert len(obligations) <= co.MAX_OBLIGATIONS
    for ob in partition:
        assert ob["id"] in co.render_case_matrix(obligations)
        assert ob["id"] in contract_card.render_contract_api_card(
            contract, inv)

    partition_id = partition[0]["id"]
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('code', ['AA:111', 'AA111-'])\n"
        "def test_case(code):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(code)\n"
    )
    sized = ts.check_test_sizing(
        [{"name": "test_case", "code": code, "intent": partition_id,
          "group": partition_id, "covers": [partition_id]}],
        [inv], require_metadata=True, contract=contract)
    assert "unknown_obligation" not in _rules(sized["blocking"])
