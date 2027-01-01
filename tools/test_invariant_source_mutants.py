"""CPU tests for deterministic source mutants."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_source_mutants as sm
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def sign(x):\n"
        "    if x < 0:\n"
        "        return -1\n"
        "    if x == 0:\n"
        "        return 0\n"
        "    return 1\n\n\n"
        "def label(s):\n"
        "    return s.strip().lower()\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1", "statement": "sign returns sign of x; label trims/lowercases",
        "target": "mypkg.core:sign"}])[0]


def test_generate_source_mutants_compile_and_vary(tmp_path):
    ws = _ws(tmp_path)
    src = (ws / "mypkg" / "core.py").read_text(encoding="utf-8")
    mutants = sm.generate_source_mutants(src, max_mutants=12)
    assert mutants
    assert len(mutants) <= 12
    for m in mutants:
        assert isinstance(m["source"], str)
        assert m["source"] != src
        compile(m["source"], "<m>", "exec")
    ops = {m.get("operation", "") for m in mutants}
    assert any("comparison" in o or "if condition" in o or "constant" in o for o in ops), ops


def test_generate_source_mutants_can_scope_to_target_symbols(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    src = (
        "def public(x, low=0):\n"
        "    if x > 0:\n"
        "        return x + 1\n"
        "    return low\n\n\n"
        "def _hidden(x):\n"
        "    if x > 10:\n"
        "        return x + 2\n"
        "    return 0\n")
    (ws / "mypkg" / "core.py").write_text(src, encoding="utf-8")
    mutants = sm.generate_source_mutants(
        src, max_mutants=16, target_symbols={"public"})
    assert mutants
    hidden_block = "def _hidden(x):\n    if x > 10:\n        return x + 2\n    return 0\n"
    assert all(hidden_block in m["source"] for m in mutants)
    # None of the private branch/boundary/call mutations leaked into output.
    assert not any("x >= 10" in m["source"] or "x > 11" in m["source"]
                   for m in mutants)
    assert any("default parameter low" in str(m.get("operation") or "")
               for m in mutants)


def test_evaluate_source_mutants_scores_weak_and_strong(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    weak = [{"name": "test_pos", "kind": "positive",
             "code": "from mypkg.core import sign\n\n\ndef test_pos():\n"
                     "    assert sign(2) == 1\n"}]
    strong = [{"name": "test_all", "kind": "positive",
               "code": "from mypkg.core import sign\n\n\ndef test_all():\n"
                       "    assert sign(-3) == -1\n"
                       "    assert sign(0) == 0\n"
                       "    assert sign(5) == 1\n"}]
    ev_weak = sm.evaluate_source_mutants(inv, weak, ws, max_mutants=12)
    ev_strong = sm.evaluate_source_mutants(inv, strong, ws, max_mutants=12)
    assert ev_weak["valid"] > 0
    assert ev_weak["caught"] < ev_strong["caught"]
    assert ev_strong["score"] > ev_weak["score"]
    assert ev_weak["survivors"]


def _default_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws_defaults"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def clamp(x, minimum=0):\n"
        "    if x < 0:\n"
        "        return minimum\n"
        "    return max(minimum, x)\n", encoding="utf-8")
    return ws


def test_generate_source_mutants_includes_defaults_boundaries_and_calls(tmp_path):
    ws = _default_ws(tmp_path)
    src = (ws / "mypkg" / "core.py").read_text(encoding="utf-8")
    mutants = sm.generate_source_mutants(src, max_mutants=20)
    assert mutants
    ops = [str(m.get("operation") or "") for m in mutants]
    assert any("default parameter" in op for op in ops), ops
    assert any("boundary" in op for op in ops), ops
    assert any("max->min" in op for op in ops), ops
    for m in mutants:
        assert m["source"] != src
        compile(m["source"], "<mutant>", "exec")


def test_smoke_mode_off_by_default_and_reports_without_mutating_tests(tmp_path, monkeypatch):
    ws = _default_ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "clamp floors x at minimum (default 0)",
        "target": "mypkg.core:clamp"}])[0]
    weak = [{"name": "test_clamp_pos", "kind": "positive",
             "code": "from mypkg.core import clamp\n\n\n"
                     "def test_clamp_pos():\n    assert clamp(5) == 5\n"}]
    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE", "off")
    off = sm.run_source_mutation_smoke(inv, weak, ws, max_mutants=4)
    assert off["enabled"] is False and off["mode"] == "off"
    assert off["tests"] == weak

    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE", "1")
    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE_MAX", "8")
    assert sm.source_mutation_smoke_mode() == "smoke"
    assert sm.source_mutation_smoke_max_mutants() == 8
    smoke = sm.run_source_mutation_smoke(inv, weak, ws, max_mutants=8)
    assert smoke["enabled"] is True and smoke["mode"] == "smoke"
    assert smoke["valid"] > 0
    assert smoke["caught"] < smoke["valid"]
    assert smoke["survivors"]
    assert any("default parameter" in s for s in smoke["survivors"])
    assert smoke["operations"]
    assert smoke["tests"] == weak


def test_generate_validated_optional_smoke_integration(tmp_path, monkeypatch):
    ws = _default_ws(tmp_path)
    invs = it.normalize_invariants([{
        "id": "I1", "statement": "clamp floors x at minimum (default 0)",
        "target": "mypkg.core:clamp"}])
    payload = {"tests": [{
        "name": "test_clamp_pos", "kind": "positive",
        "code": "from mypkg.core import clamp\n\n\n"
                "def test_clamp_pos():\n    assert clamp(5) == 5\n"}],
        "mutations": []}

    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}

    monkeypatch.delenv("INVARIANT_SOURCE_MUTATION_SMOKE", raising=False)
    off = it.generate_validated(chat, invs, ws, fanout=1, repair_rounds=1)
    assert "source_mutation_smoke" not in off["I1"]

    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE", "smoke")
    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE_MAX", "4")
    on = it.generate_validated(chat, invs, ws, fanout=1, repair_rounds=1)
    rec = on["I1"]
    smoke = rec["source_mutation_smoke"]
    assert smoke["enabled"] is True and smoke["mode"] == "smoke"
    assert smoke["valid"] > 0
    assert "tests" not in smoke
    assert len(rec["generation"]["tests"]) == 1


def test_smoke_repair_mode_validator_can_reject_added_tests(tmp_path):
    ws = _default_ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "clamp floors x at minimum (default 0)",
        "target": "mypkg.core:clamp"}])[0]
    weak = [{"name": "test_clamp_pos", "kind": "positive",
             "code": "from mypkg.core import clamp\n\n\n"
                     "def test_clamp_pos():\n    assert clamp(5) == 5\n"}]

    def chat(msgs, n):
        return {"content": json.dumps({"tests": [{
            "name": "test_clamp_zero", "kind": "positive",
            "code": "from mypkg.core import clamp\n\n\n"
                    "def test_clamp_zero():\n    assert clamp(0) == 0\n"}]})}

    out = sm.run_source_mutation_smoke(
        inv, weak, ws, mode="repair", max_mutants=4, chat_fn=chat,
        added_validator=lambda _tests: {
            "ok": False, "blocking": [{"rule": "missing_metadata"}]})
    assert out["repair"]["validator_rejected"]
    assert out["tests"] == weak


def test_build_report_records_optional_smoke_metadata(tmp_path, monkeypatch):
    ws = _default_ws(tmp_path)
    invs = ["clamp floors x at minimum (default 0)"]
    payload = {"tests": [{
        "name": "test_clamp_pos", "kind": "positive",
        "code": "from mypkg.core import clamp\n\n\n"
                "def test_clamp_pos():\n    assert clamp(5) == 5\n"}],
        "mutations": []}

    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}

    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE", "smoke")
    monkeypatch.setenv("INVARIANT_SOURCE_MUTATION_SMOKE_MAX", "2")
    report = it.build_report(chat, invs, ws, fanout=1)
    smoke = report["invariants"][0].get("source_mutation_smoke")
    assert isinstance(smoke, dict) and smoke.get("enabled") is True
    assert smoke.get("mode") == "smoke"
    assert "tests" not in smoke


def test_repair_with_source_mutants_adds_killing_test(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    initial = [{"name": "test_neg", "kind": "positive",
                "code": "from mypkg.core import sign\n\n\ndef test_neg():\n"
                        "    assert sign(-3) == -1\n"}]
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "SURVIVED" in msgs[1]["content"]
        return {"content": json.dumps({"tests": [{
            "name": "test_zero_and_pos", "kind": "positive",
            "code": "from mypkg.core import sign\n\n\ndef test_zero_and_pos():\n"
                    "    assert sign(0) == 0\n"
                    "    assert sign(5) == 1\n"}]})}

    out = sm.repair_with_source_mutants(chat, inv, initial, ws,
                                        max_mutants=8, rounds=1)
    assert calls["n"] == 1
    assert out["added"] >= 1
    assert any(t["name"] == "test_zero_and_pos" for t in out["tests"])
    assert out["history"][0]["survivors"] > 0


def _feature_source(variant: str = "alpha") -> str:
    fn_main = f"fn_{variant}"
    fn_other = f"fn2_{variant}"
    cls = f"Box_{variant}"
    val = f"val_{variant}"
    amt = f"amt_{variant}"
    floors = f"floor_{variant}"
    total = f"total_{variant}"
    flag = f"flag_{variant}"
    kind = f"kind_{variant}"
    first = f"first_{variant}"
    second = f"second_{variant}"
    items = f"items_{variant}"
    copied = f"copied_{variant}"
    clone = f"clone_{variant}"
    ordered = f"ordered_{variant}"
    label = f"label_{variant}"
    rev = f"reverse_{variant}"
    return (
        f"class {cls}:\n"
        f"    def __init__(self, {val}=0):\n"
        f"        self.{val} = {val}\n"
        f"    def {fn_main}(self, {amt}, {floors}=0):\n"
        f"        {total} = {floors} + 2\n"
        f"        {flag} = True\n"
        f"        {kind} = type({amt}) is str\n"
        f"        if {amt} > {floors} and {amt}:\n"
        f"            self.{val} = {total} + {amt}\n"
        f"        {total} += 1\n"
        f"        {first} = 1\n"
        f"        {second} = 2\n"
        f"        ({first}, {second}) = ({second}, {first})\n"
        f"        if not isinstance({amt}, int):\n"
        f"            raise ValueError('bad')\n"
        f"        if {amt}:\n"
        f"            return {total} + 1\n"
        f"        return True\n"
        f"    def {fn_other}(self, {items}, {rev}=False):\n"
        f"        {copied} = list({items})\n"
        f"        {clone} = {items}.copy()\n"
        f"        {ordered} = sorted({copied})\n"
        f"        {ordered}.sort(reverse=True)\n"
        f"        {label} = str({items}).strip().lower()\n"
        f"        return max({ordered}, {label}) if {rev} else min({ordered}, {label})\n"
    )


def _assert_valid_mutants(src: str, mutants: list[dict]) -> None:
    assert mutants
    for item in mutants:
        assert isinstance(item["source"], str)
        assert item["source"] != src
        compile(item["source"], "<mutant>", "exec")
        assert isinstance(item.get("mutation_class"), str) \
            and item["mutation_class"]
        assert isinstance(item.get("operation"), str) and item["operation"]
        assert isinstance(item.get("operator"), str) and item["operator"]
        assert isinstance(item.get("description"), str) and item["description"]


def test_generate_source_mutants_tags_all_operator_classes():
    src = _feature_source()
    mutants = sm.generate_source_mutants(src, max_mutants=240)
    _assert_valid_mutants(src, mutants)
    classes = {m["mutation_class"] for m in mutants}
    assert set(sm.MUTATION_CLASS_ORDER) <= classes, sorted(classes)
    operators = {m["operator"] for m in mutants}
    for expected in (
            "default_literal", "comparison_flip", "comparison_shift",
            "branch_negate", "branch_true", "branch_false", "boolop_swap",
            "constant_numeric", "constant_bool", "call_minmax_swap",
            "normalization_drop", "return_none", "return_negate",
            "return_literal", "raise_remove", "raise_type", "assign_drop",
            "assign_negate", "assign_swap", "assign_self_swap",
            "augassign_drop", "augassign_op", "order_reverse_add",
            "order_reverse_toggle", "alias_drop_list", "alias_drop_copy",
            "guard_condition_true", "guard_condition_false",
            "guard_condition_unnegate", "guard_call_true",
            "guard_call_false", "type_compare_true", "type_compare_false"):
        assert expected in operators, expected
    boundary = [m for m in mutants
                if m["mutation_class"] == "boundary"]
    assert all("comparison" in m["operator"] for m in boundary)
    assert any("flip comparison" in m["operation"] for m in boundary)
    assert any("boundary" in m["operation"] for m in boundary)


def test_generate_source_mutants_return_error_order_alias_validation_ops():
    src = (
        "def ret_none():\n    return 5\n\n\n"
        "def ret_bool():\n    return True\n\n\n"
        "def ret_str():\n    return 'ok'\n\n\n"
        "def raiser(v):\n    if v:\n        raise ValueError('nope')\n"
        "    return 0\n\n\n"
        "def sorter(xs, rev):\n"
        "    a = sorted(xs)\n"
        "    b = sorted(xs, reverse=True)\n"
        "    c = sorted(xs, reverse=rev)\n"
        "    xs.sort()\n"
        "    xs.sort(reverse=True)\n"
        "    return a\n\n\n"
        "def copier(x):\n"
        "    a = list(x)\n"
        "    b = dict(x)\n"
        "    c = x.copy()\n"
        "    d = tuple(x)\n"
        "    return a\n\n\n"
        "def type_guard(x):\n"
        "    return type(x) is str\n\n\n"
        "def guard(x):\n"
        "    if not isinstance(x, int):\n"
        "        raise TypeError('bad')\n"
        "    if type(x) is str:\n"
        "        return 1\n"
        "    return 0\n"
    )
    mutants = sm.generate_source_mutants(src, max_mutants=200)
    _assert_valid_mutants(src, mutants)
    ret = [m for m in mutants if m["mutation_class"] == "return"]
    assert any(m["operator"] == "return_none"
               and "return None" in m["source"] for m in ret)
    assert any(m["operator"] == "return_negate"
               and "return not (" in m["source"] for m in ret)
    assert any(m["operator"] == "return_literal"
               and "return 6" in m["source"] for m in ret)
    assert any(m["operator"] == "return_literal"
               and "return False" in m["source"] for m in ret)
    assert any(m["operator"] == "return_literal"
               and "return 'okx'" in m["source"] for m in ret)
    err = [m for m in mutants if m["mutation_class"] == "error"]
    assert any(m["operator"] == "raise_remove"
               and "pass" in m["source"] for m in err)
    assert any(m["operator"] == "raise_type"
               and "RuntimeError" in m["source"] for m in err)
    order = [m for m in mutants if m["mutation_class"] == "order"]
    assert {m["operator"] for m in order} == {
        "order_reverse_add", "order_reverse_toggle"}
    assert any("reverse=True" in m["source"] for m in order)
    assert any("reverse=False" in m["source"] for m in order)
    assert any("not rev" in m["source"] for m in order)
    alias = [m for m in mutants if m["mutation_class"] == "alias"]
    assert {m["operator"] for m in alias} >= {
        "alias_drop_list", "alias_drop_dict", "alias_drop_copy",
        "alias_drop_tuple"}
    assert any("b = x" in m["source"] for m in alias)
    validation = [m for m in mutants
                  if m["mutation_class"] == "validation"]
    ops = {m["operator"] for m in validation}
    assert "guard_condition_true" in ops
    assert "guard_condition_false" in ops
    assert "guard_condition_unnegate" in ops
    assert "guard_call_true" in ops and "guard_call_false" in ops
    assert "type_compare_true" in ops and "type_compare_false" in ops
    assert any("if isinstance(x, int):" in m["source"]
               for m in validation)
    assert any("if True:" in m["source"]
               or "if False:" in m["source"] for m in validation)


def test_generate_source_mutants_state_ops_compile_and_tag():
    src = _feature_source()
    mutants = sm.generate_source_mutants(src, max_mutants=240)
    _assert_valid_mutants(src, mutants)
    state = [m for m in mutants if m["mutation_class"] == "state"]
    ops = {m["operator"] for m in state}
    assert ops >= {
        "assign_drop", "assign_negate", "assign_swap",
        "assign_self_swap", "augassign_drop", "augassign_op"}
    assert any("pass" in m["source"] for m in state)
    assert any("not (" in m["source"] for m in state)
    assert any(" += " in m["source"] or " -= " in m["source"]
               for m in state)


def test_generate_source_mutants_round_robin_cap_and_determinism():
    src = _feature_source()
    first = sm.generate_source_mutants(src, max_mutants=13)
    second = sm.generate_source_mutants(src, max_mutants=13)
    _assert_valid_mutants(src, first)
    assert [m["source"] for m in first] == [m["source"] for m in second]
    assert [(m["mutation_class"], m["operator"]) for m in first] == \
        [(m["mutation_class"], m["operator"]) for m in second]
    assert len(first) == 13
    assert {m["mutation_class"] for m in first} == set(sm.MUTATION_CLASS_ORDER)
    capped = sm.generate_source_mutants(src, max_mutants=5)
    _assert_valid_mutants(src, capped)
    assert len(capped) == 5
    assert len({m["mutation_class"] for m in capped}) == 5
    one = sm.generate_source_mutants(src, max_mutants=1)
    assert len(one) == 1 and one[0]["mutation_class"] == "default"


def test_generate_source_mutants_rename_invariance_and_negative_control():
    alpha_src = _feature_source("alpha")
    beta_src = _feature_source("beta")
    alpha = sm.generate_source_mutants(alpha_src, max_mutants=240)
    beta = sm.generate_source_mutants(beta_src, max_mutants=240)
    _assert_valid_mutants(alpha_src, alpha)
    _assert_valid_mutants(beta_src, beta)
    from collections import Counter
    alpha_counts = Counter(
        (m["mutation_class"], m["operator"]) for m in alpha)
    beta_counts = Counter(
        (m["mutation_class"], m["operator"]) for m in beta)
    assert alpha_counts == beta_counts
    plain_src = "def plain(value):\n    return value + 1\n"
    plain = sm.generate_source_mutants(plain_src, max_mutants=100)
    _assert_valid_mutants(plain_src, plain)
    plain_classes = {m["mutation_class"] for m in plain}
    assert plain_classes <= {"return", "constant"}
    assert "return" in plain_classes and "constant" in plain_classes


def test_evaluate_source_mutants_class_summaries_and_kill_matrix(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def bump(x):\n"
        "    if x < 0:\n"
        "        raise ValueError('neg')\n"
        "    return x + 1\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "bump adds one and rejects negatives",
        "target": "mypkg.core:bump"}])[0]
    tests = [{"name": "test_bump_pos", "kind": "positive",
              "code": "from mypkg.core import bump\n\n\n"
                      "def test_bump_pos():\n    assert bump(2) == 3\n"}]
    ev = sm.evaluate_source_mutants(
        inv, tests, ws, max_mutants=5, batch_tests=False)
    assert ev["valid"] > 0
    assert ev["caught"] > 0
    assert ev["caught"] < ev["valid"]
    assert ev["infra"] == 0
    for key in ("by_class", "valid_by_class", "caught_by_class",
                "class_kill_ratio", "survivors_by_class", "kill_matrix"):
        assert key in ev
    assert sum(ev["by_class"].values()) == len(ev["mutants"])
    assert sum(ev["valid_by_class"].values()) == ev["valid"]
    assert sum(ev["caught_by_class"].values()) == ev["caught"]
    assert set(ev["by_class"]) == set(ev["valid_by_class"])
    assert set(ev["by_class"]) == set(ev["caught_by_class"])
    for cls, ratio in ev["class_kill_ratio"].items():
        valid_n = ev["valid_by_class"][cls]
        assert ratio == (round(ev["caught_by_class"][cls] / valid_n, 3)
                         if valid_n else 0.0)
    assert sum(len(v) for v in ev["survivors_by_class"].values()) == \
        len(ev["survivors"])
    assert ev["survivors_by_class"].get("error")
    matrix = ev["kill_matrix"]
    assert isinstance(matrix, list)
    assert 0 < len(matrix) <= sm._KILL_MATRIX_MAX_ROWS
    assert len(matrix) == len(ev["mutants"])
    for row in matrix:
        assert {"index", "description", "mutation_class", "path",
                "valid", "caught", "outcome", "killer_tests"} <= set(row)
        assert len(row["killer_tests"]) <= sm._KILL_MATRIX_MAX_TESTS
    caught_rows = [r for r in ev["mutants"]
                   if r["valid"] and r["caught"]]
    assert caught_rows
    assert all("test_bump_pos" in r["killer_tests"] for r in caught_rows)


def test_evaluate_source_mutants_excludes_infra_and_bounds_matrix(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "samplepkg").mkdir(parents=True)
    (ws / "samplepkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "samplepkg" / "mod.py").write_text(
        "def calc(x):\n    return x + 1\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "calc adds one",
        "target": "samplepkg.mod:calc"}])[0]
    tests = [{"name": "test_calc", "kind": "positive",
              "code": "from samplepkg.mod import calc\n\n\n"
                      "def test_calc():\n    assert calc(1) == 2\n"}]

    def fake_pytest(scratch, test_file, timeout=30):
        target = scratch / "samplepkg" / "mod.py"
        text = target.read_text(encoding="utf-8")
        if "TIMEOUT_MARKER" in text:
            return {"ok": False, "rc": None, "tail": "timeout after 30s"}
        if "IMPORT_MARKER" in text:
            return {"ok": False, "rc": 1,
                    "tail": "E   ImportError: cannot import name 'calc'"}
        if "INFRA_MARKER" in text:
            return {"ok": False, "rc": 4, "tail": "usage error"}
        if "CAUGHT_MARKER" in text:
            return {"ok": False, "rc": 1,
                    "tail": "E   AssertionError: assert 3 == 2"}
        return {"ok": True, "rc": 0, "tail": "1 passed"}

    monkeypatch.setattr(sm.it, "run_pytest", fake_pytest)
    mutants = [
        {"description": "caught mutant", "operation": "return literal",
         "mutation_class": "return", "path": "samplepkg/mod.py",
         "source": "def calc(x):\n    # CAUGHT_MARKER\n    return x + 2\n"},
        {"description": "survived mutant", "operation": "drop assignment to x",
         "path": "samplepkg/mod.py",
         "source": "def calc(x):\n    # survived\n    return x + 1\n"},
        {"description": "timeout mutant", "operation": "op timeout",
         "mutation_class": "error", "path": "samplepkg/mod.py",
         "source": "def calc(x):\n    # TIMEOUT_MARKER\n    return x + 1\n"},
        {"description": "import mutant", "operation": "op import",
         "mutation_class": "alias", "path": "samplepkg/mod.py",
         "source": "def calc(x):\n    # IMPORT_MARKER\n    return x + 1\n"},
        {"description": "infra mutant", "operation": "op infra",
         "mutation_class": "order", "path": "samplepkg/mod.py",
         "source": "def calc(x):\n    # INFRA_MARKER\n    return x + 1\n"},
    ]
    ev = sm.evaluate_source_mutants(inv, tests, ws, mutants)
    assert ev["valid"] == 2
    assert ev["caught"] == 1
    assert ev["score"] == 0.5
    assert ev["infra"] == 3
    outcomes = {r["description"]: r for r in ev["mutants"]}
    for name in ("timeout mutant", "import mutant", "infra mutant"):
        row = outcomes[name]
        assert row["valid"] is False
        assert row["caught"] is False
        assert row["outcome"] == "infra"
        assert row.get("infra_kind") in {"timeout", "import", "infra"}
    assert outcomes["survived mutant"]["mutation_class"] == "state"
    assert outcomes["caught mutant"]["outcome"] == "caught"
    assert outcomes["survived mutant"]["outcome"] == "survived"
    assert ev["by_class"] == {
        "return": 1, "state": 1, "error": 1, "alias": 1, "order": 1}
    assert ev["valid_by_class"]["return"] == 1
    assert ev["valid_by_class"]["state"] == 1
    assert ev["valid_by_class"]["error"] == 0
    assert ev["caught_by_class"]["return"] == 1
    assert ev["caught_by_class"]["error"] == 0
    assert ev["class_kill_ratio"]["return"] == 1.0
    assert ev["class_kill_ratio"]["order"] == 0.0
    assert "error" not in ev["survivors_by_class"]
    assert "alias" not in ev["survivors_by_class"]
    assert ev["survivors"] == ["survived mutant"]

    many = [
        {"description": f"survivor {i}", "operation": "return literal",
         "mutation_class": "return", "path": "samplepkg/mod.py",
         "source": f"def calc(x):\n    # keep {i}\n    return x + 1\n"}
        for i in range(80)
    ]
    big = sm.evaluate_source_mutants(inv, tests, ws, many)
    assert big["valid"] == 80 and big["caught"] == 0
    assert len(big["kill_matrix"]) == sm._KILL_MATRIX_MAX_ROWS
    assert all(len(row["killer_tests"]) <= sm._KILL_MATRIX_MAX_TESTS
               for row in big["kill_matrix"])
    assert big["by_class"]["return"] == 80
    assert big["class_kill_ratio"]["return"] == 0.0
