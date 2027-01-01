"""CPU tests for synthetic suite isolation, flake and assertion metrics."""
from __future__ import annotations

import json
from pathlib import Path

from harness.invariant.support import suite_checks as sc


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_check_suite_isolation_passing_suite_including_inactive_tests(tmp_path):
    scratch = tmp_path / "scratch"
    good_a = _write(scratch / "tests" / "test_a.py", (
        "import pytest\n\n"
        "def test_plain():\n"
        "    assert 2 + 2 == 4\n\n"
        "@pytest.mark.skip(reason='synthetic')\n"
        "def test_skipped():\n"
        "    assert False\n\n"
        "def test_conditional_inactive():\n"
        "    if False:\n"
        "        assert False\n\n"
        "def test_empty():\n"
        "    pass\n"
    ))
    good_b = _write(scratch / "tests" / "test_b.py", (
        "import pytest\n\n"
        "def test_raises_ok():\n"
        "    with pytest.raises(ValueError):\n"
        "        int('not-an-int')\n\n"
        "def test_plain_b():\n"
        "    assert 'a' + 'b' == 'ab'\n"
    ))
    _write(scratch / "tests" / "test_unlisted.py", (
        "def test_never_run():\n"
        "    assert False\n"
    ))
    res = sc.check_suite_isolation(
        [good_a, good_b], scratch, timeout=30)
    assert res["ok"] is True
    assert res["combined_ok"] is True
    assert res["reverse_order_ok"] is True
    assert res["repeat_ok"] is True
    assert res["order_dependent"] is False
    assert res["order_parseable"] is True
    assert res["order_dependent_tests"] == []
    assert res["repeat_unstable"] is False
    assert res["flaky_tests"] == []
    assert res["errors"] == []
    assert res["files"] == ["tests/test_a.py", "tests/test_b.py"]
    assert res["file_count"] == 2
    assert set(res["runs"]) == {"combined", "reverse_order", "repeat"}
    assert set(res["commands"]) == {"combined", "reverse_order", "repeat"}
    assert set(res["results"]) == {"combined", "reverse_order", "repeat"}
    for run in res["runs"].values():
        assert run["status"] == "pass"
        assert run["ok"] is True
        assert run["failed_tests"] == []
        assert run["command"]
    combined_cmd = res["runs"]["combined"]["command"]
    assert "test_a.py" in combined_cmd and "test_b.py" in combined_cmd
    assert "test_unlisted.py" not in combined_cmd
    reverse_cmd = res["runs"]["reverse_order"]["command"]
    assert reverse_cmd.index("test_b.py") < reverse_cmd.index("test_a.py")
    assert json.dumps(res)


def test_check_suite_isolation_shared_global_state_pollution(tmp_path):
    scratch = tmp_path / "scratch"
    _write(scratch / "state_mod.py", "STATE = {'dirty': False}\n")
    alpha = _write(scratch / "tests" / "test_alpha.py", (
        "import state_mod\n\n"
        "def test_alpha():\n"
        "    state_mod.STATE['dirty'] = True\n"
        "    assert state_mod.STATE['dirty'] is True\n"
    ))
    beta = _write(scratch / "tests" / "test_beta.py", (
        "import state_mod\n\n"
        "def test_beta():\n"
        "    assert state_mod.STATE['dirty'] is False\n"
    ))
    res = sc.check_suite_isolation([alpha, beta], scratch, timeout=30)
    assert res["ok"] is False
    assert res["combined_ok"] is False
    assert res["reverse_order_ok"] is True
    assert res["repeat_ok"] is False
    assert res["order_dependent"] is True
    assert res["order_parseable"] is True
    assert res["order_dependent_tests"] == [
        "tests/test_beta.py::test_beta"]
    assert "tests/test_beta.py::test_beta" in res["combined_failures"]
    assert res["reverse_failures"] == []
    assert res["repeat_unstable"] is False
    assert res["errors"] == []


def test_check_suite_isolation_reverse_only_order_dependence(tmp_path):
    scratch = tmp_path / "scratch"
    _write(scratch / "state_mod2.py", "STATE = 'ok'\n")
    alpha = _write(scratch / "tests" / "test_alpha.py", (
        "import state_mod2\n\n"
        "def test_alpha():\n"
        "    assert state_mod2.STATE != 'bad'\n"
    ))
    beta = _write(scratch / "tests" / "test_beta.py", (
        "import state_mod2\n\n"
        "def test_beta():\n"
        "    assert state_mod2.STATE == 'ok'\n"
        "    state_mod2.STATE = 'bad'\n"
    ))
    res = sc.check_suite_isolation([alpha, beta], scratch, timeout=30)
    assert res["ok"] is False
    assert res["combined_ok"] is True
    assert res["reverse_order_ok"] is False
    assert res["repeat_ok"] is True
    assert res["order_dependent"] is True
    assert res["order_parseable"] is True
    assert res["order_dependent_tests"] == [
        "tests/test_alpha.py::test_alpha"]
    assert res["combined_failures"] == []
    assert "tests/test_alpha.py::test_alpha" in res["reverse_failures"]
    assert res["repeat_unstable"] is False


def test_check_suite_isolation_repeat_instability(tmp_path):
    scratch = tmp_path / "scratch"
    counter = _write(scratch / "tests" / "test_counter.py", (
        "from pathlib import Path\n\n"
        "def test_first_two_runs_pass():\n"
        "    marker = Path('run_count.txt')\n"
        "    count = int(marker.read_text(encoding='utf-8')) "
        "if marker.exists() else 0\n"
        "    marker.write_text(str(count + 1), encoding='utf-8')\n"
        "    assert count < 2\n"
    ))
    res = sc.check_suite_isolation([counter], scratch, timeout=30)
    assert res["ok"] is False
    assert res["combined_ok"] is True
    assert res["reverse_order_ok"] is True
    assert res["repeat_ok"] is False
    assert res["repeat_unstable"] is True
    assert res["flaky_tests"] == [
        "tests/test_counter.py::test_first_two_runs_pass"]
    assert res["order_dependent"] is False
    assert res["order_dependent_tests"] == []
    assert res["errors"] == []


def test_check_suite_isolation_timeout_fails_closed(tmp_path):
    scratch = tmp_path / "scratch"
    slow = _write(scratch / "tests" / "test_slow.py", (
        "import time\n\n"
        "def test_slow():\n"
        "    time.sleep(10)\n"
    ))
    res = sc.check_suite_isolation([slow], scratch, timeout=0.6)
    assert res["ok"] is False
    assert res["combined_ok"] is False
    assert res["reverse_order_ok"] is False
    assert res["repeat_ok"] is False
    assert res["order_parseable"] is False
    assert len(res["runs"]) == 3
    for run in res["runs"].values():
        assert run["status"] == "timeout"
        assert run["ok"] is False
        assert run["rc"] is None
        assert "timeout" in (run["error"] or "")
    assert len(res["errors"]) == 3
    assert all("timeout" in item for item in res["errors"])
    assert json.dumps(res)


def test_check_suite_isolation_invalid_inputs_fail_closed(tmp_path):
    scratch = tmp_path / "scratch"
    valid = _write(scratch / "tests" / "test_ok.py", (
        "def test_ok():\n"
        "    assert True is True\n"
    ))
    outside = _write(tmp_path / "outside_test.py", (
        "def test_outside():\n"
        "    assert True is True\n"
    ))
    missing = sc.check_suite_isolation(
        [scratch / "tests" / "test_missing.py"], scratch, timeout=5)
    assert missing["ok"] is False
    assert missing["combined_ok"] is False
    assert missing["reverse_order_ok"] is False
    assert missing["repeat_ok"] is False
    assert missing["runs"] == {}
    assert missing["errors"]
    again = sc.check_suite_isolation(
        [scratch / "tests" / "test_missing.py"], scratch, timeout=5)
    assert again == missing
    outside_res = sc.check_suite_isolation([outside], scratch, timeout=5)
    assert outside_res["ok"] is False
    assert outside_res["runs"] == {}
    assert outside_res["errors"] == [
        "test file path outside scratch directory"]
    empty = sc.check_suite_isolation([], scratch, timeout=5)
    assert empty["ok"] is False
    assert empty["errors"] == ["no test files supplied"]
    duplicate = sc.check_suite_isolation([valid, valid], scratch, timeout=5)
    assert duplicate["ok"] is False
    assert duplicate["runs"] == {}
    assert any("duplicate test file" in item for item in duplicate["errors"])
    bad_timeout = sc.check_suite_isolation([valid], scratch, timeout=0)
    assert bad_timeout["ok"] is False
    assert bad_timeout["runs"] == {}
    assert bad_timeout["errors"] == ["invalid timeout"]
    bad_scratch = sc.check_suite_isolation(
        [valid], tmp_path / "missing-scratch", timeout=5)
    assert bad_scratch["ok"] is False
    assert bad_scratch["errors"] == ["scratch directory missing"]


def test_rerun_first_fail_flaky_detects_fail_then_pass(tmp_path):
    scratch = tmp_path / "scratch"
    test_file = _write(scratch / "tests" / "test_retry.py", (
        "from pathlib import Path\n\n"
        "def test_flake():\n"
        "    marker = Path('flake_marker.txt')\n"
        "    if marker.exists():\n"
        "        assert True is True\n"
        "    else:\n"
        "        marker.write_text('seen', encoding='utf-8')\n"
        "        assert False\n"
    ))
    res = sc.rerun_first_fail_flaky(test_file, scratch, timeout=30)
    assert res["ok"] is False
    assert res["checked"] is True
    assert res["determined"] is True
    assert res["flaky"] is True
    assert res["reran"] is True
    assert res["reason"] == "failed_then_passed"
    assert res["source"] == "run"
    assert res["first_ok"] is False
    assert res["first_status"] == "fail"
    assert res["rerun_ok"] is True
    assert res["rerun_status"] == "pass"
    assert res["first"]["failed_tests"] == [
        "tests/test_retry.py::test_flake"]
    assert res["rerun"]["failed_tests"] == []
    assert res["errors"] == []
    assert json.dumps(res)
    again = sc.rerun_first_fail_flaky(test_file, scratch, timeout=30)
    assert again["ok"] is True
    assert again["flaky"] is False
    assert again["reran"] is False
    assert again["reason"] == "baseline_passed"
    assert again["rerun"] is None


def test_rerun_first_fail_flaky_baseline_provided_and_errors(tmp_path):
    scratch = tmp_path / "scratch"
    always_fail = _write(scratch / "tests" / "test_always.py", (
        "def test_always():\n"
        "    assert 1 == 2\n"
    ))
    baseline = {
        "ok": False,
        "status": "fail",
        "rc": 1,
        "tail": ("FAILED tests/test_always.py::test_always - "
                 "AssertionError\n1 failed"),
    }
    res = sc.rerun_first_fail_flaky(
        always_fail, scratch, baseline=baseline, timeout=30)
    assert res["ok"] is True
    assert res["checked"] is True
    assert res["determined"] is True
    assert res["flaky"] is False
    assert res["reran"] is True
    assert res["reason"] == "failed_then_failed"
    assert res["source"] == "provided"
    assert res["first_ok"] is False
    assert res["first_status"] == "fail"
    assert res["first"]["failed_tests"] == [
        "tests/test_always.py::test_always"]
    assert res["rerun_ok"] is False
    assert res["rerun_status"] == "fail"
    assert res["errors"] == []
    passed = sc.rerun_first_fail_flaky(
        always_fail, scratch, baseline=True, timeout=30)
    assert passed["ok"] is True
    assert passed["first_ok"] is True
    assert passed["first_status"] == "pass"
    assert passed["reran"] is False
    assert passed["rerun"] is None
    assert passed["flaky"] is False
    assert passed["reason"] == "baseline_passed"
    invalid = sc.rerun_first_fail_flaky(
        always_fail, scratch, baseline={"status": "fail"}, timeout=30)
    assert invalid["ok"] is False
    assert invalid["checked"] is False
    assert invalid["reason"] == "invalid_baseline"
    assert invalid["errors"] == ["baseline result missing ok"]


def test_rerun_first_fail_flaky_timeout_and_invalid_file(tmp_path):
    scratch = tmp_path / "scratch"
    slow = _write(scratch / "tests" / "test_slow.py", (
        "import time\n\n"
        "def test_slow():\n"
        "    time.sleep(10)\n"
    ))
    res = sc.rerun_first_fail_flaky(slow, scratch, timeout=0.6)
    assert res["ok"] is False
    assert res["flaky"] is False
    assert res["determined"] is False
    assert res["reason"] == "rerun_timeout"
    assert res["first_status"] == "timeout"
    assert res["rerun_status"] == "timeout"
    assert len(res["errors"]) == 2
    assert all("timeout" in item for item in res["errors"])
    missing = sc.rerun_first_fail_flaky(
        scratch / "tests" / "test_missing.py", scratch, timeout=5)
    assert missing["ok"] is False
    assert missing["checked"] is False
    assert missing["flaky"] is False
    assert missing["rerun"] is None
    assert missing["reason"] == "not_run"
    assert missing["errors"]
    bad_timeout = sc.rerun_first_fail_flaky(
        slow, scratch, timeout=0)
    assert bad_timeout["ok"] is False
    assert bad_timeout["checked"] is False
    assert bad_timeout["errors"] == ["invalid timeout"]


_MAIN_ASSERTION_TESTS = [
    {"name": "test_math", "code": (
        "import pytest\n"
        "def test_math():\n"
        "    assert 1 + 1 == 2\n"
        "    with pytest.raises(ValueError):\n"
        "        int('x')\n"
    )},
    {"name": "test_conditional", "code": (
        "def test_conditional():\n"
        "    flag = False\n"
        "    if flag:\n"
        "        assert False\n"
    )},
    {"name": "test_empty", "code": (
        "def test_empty():\n"
        "    pass\n"
    )},
    {"name": "test_weak", "code": (
        "def test_weak():\n"
        "    result = True\n"
        "    assert result\n"
    )},
]


def test_executed_assertion_metrics_static_only_and_vacuous():
    res = sc.executed_assertion_metrics(_MAIN_ASSERTION_TESTS)
    assert res["ok"] is True
    assert res["test_count"] == 4
    assert res["static_assert_sites"] == 4
    assert res["static_assert_statement_sites"] == 3
    assert res["static_raises_sites"] == 1
    assert res["executed_assert_sites"] is None
    assert res["executed_assert_ratio"] is None
    assert res["execution_data_provided"] is False
    assert res["executed_assert_measurement_complete"] is False
    assert res["vacuous_tests"] == ["test_empty"]
    assert res["vacuous_test_count"] == 1
    assert res["zero_executed_assertion_tests"] == []
    assert res["zero_executed_assertion_count"] == 0
    assert res["unmeasured_tests"] == []
    assert res["unmeasured_test_count"] == 0
    assert res["weak_assertion_sites"] == 2
    assert res["weak_assertion_ratio"] == 0.667
    assert res["assertion_quality_stats"]["assertions"] == 3
    assert res["assertion_quality_stats"]["weak"] == 2
    assert any("conditionally executed" in item
               for item in res["assumptions"])
    assert any("not provided" in item for item in res["assumptions"])
    assert json.dumps(res)
    assert res == sc.executed_assertion_metrics(_MAIN_ASSERTION_TESTS)


def test_executed_assertion_metrics_intersects_executed_lines():
    executed = {
        "test_math": [3, 4],
        "test_conditional": [2],
        "test_empty": [1],
    }
    res = sc.executed_assertion_metrics(
        _MAIN_ASSERTION_TESTS, executed)
    assert res["ok"] is True
    assert res["execution_data_provided"] is True
    assert res["static_assert_sites"] == 4
    assert res["executed_assert_sites"] == 2
    assert res["executed_assert_ratio"] == 0.667
    assert res["executed_assert_ratio_of_all_static"] == 0.5
    assert res["measured_test_count"] == 3
    assert res["unmeasured_test_count"] == 1
    assert res["executed_assert_measurement_complete"] is False
    assert res["vacuous_tests"] == ["test_empty"]
    assert res["zero_executed_assertion_tests"] == ["test_conditional"]
    assert res["zero_executed_assertion_count"] == 1
    assert res["unmeasured_tests"] == ["test_weak"]
    assert any("computed only over measured tests" in item
               for item in res["assumptions"])
    by_name = {item["name"]: item for item in res["tests"]}
    assert by_name["test_math"]["static_assert_sites"] == 2
    assert by_name["test_math"]["executed_assert_sites"] == 2
    assert by_name["test_math"]["executed_assert_ratio"] == 1.0
    assert by_name["test_conditional"]["zero_executed_assertions"] is True
    assert by_name["test_conditional"]["assertion_lines"] == [4]
    assert by_name["test_empty"]["vacuous"] is True
    assert by_name["test_weak"]["measured"] is False
    assert by_name["test_weak"]["executed_assert_sites"] is None
    assert json.dumps(res)


def test_executed_assertion_metrics_skipped_and_same_line_sites():
    tests = [
        {"name": "test_skipped", "code": (
            "import pytest\n"
            "@pytest.mark.skip(reason='skip')\n"
            "def test_skipped():\n"
            "    assert False\n"
        )},
        {"name": "test_multi", "code": (
            "def test_multi():\n"
            "    assert 1 == 1; assert 2 == 2\n"
        )},
    ]
    executed = {
        "test_skipped": [1, 3],
        "test_multi": [2],
    }
    res = sc.executed_assertion_metrics(tests, executed)
    assert res["ok"] is True
    assert res["static_assert_sites"] == 3
    assert res["executed_assert_sites"] == 2
    assert res["executed_assert_ratio"] == 0.667
    assert res["zero_executed_assertion_tests"] == ["test_skipped"]
    assert res["vacuous_tests"] == []
    assert res["executed_assert_measurement_complete"] is True
    by_name = {item["name"]: item for item in res["tests"]}
    assert by_name["test_skipped"]["executed_assert_sites"] == 0
    assert by_name["test_multi"]["static_assert_sites"] == 2
    assert by_name["test_multi"]["executed_assert_sites"] == 2
    assert by_name["test_multi"]["executed_assert_ratio"] == 1.0
    assert any("line-based" in item for item in res["assumptions"])


def test_executed_assertion_metrics_parse_errors_bounds_and_input_errors():
    broken = sc.executed_assertion_metrics([
        {"name": "test_broken", "code": "def broken(:\n"},
    ])
    assert broken["ok"] is False
    assert broken["parse_errors"] == ["test_broken"]
    assert broken["parse_error_count"] == 1
    assert broken["tests"][0]["parse_ok"] is False
    assert broken["static_assert_sites"] == 0
    assert broken["vacuous_tests"] == []

    empty_tests = [
        {"name": "test_one", "code": "def test_one():\n    pass\n"},
        {"name": "test_two", "code": "def test_two():\n    pass\n"},
    ]
    bounded = sc.executed_assertion_metrics(
        empty_tests, max_tests=1, max_names=1)
    assert bounded["ok"] is True
    assert bounded["test_count"] == 2
    assert bounded["test_details_truncated"] is True
    assert len(bounded["tests"]) == 1
    assert bounded["vacuous_test_count"] == 2
    assert bounded["vacuous_tests"] == ["test_one"]
    assert bounded["max_tests"] == 1
    assert bounded["max_names"] == 1

    invalid_lines = sc.executed_assertion_metrics(
        [{"name": "test_one", "code": _MAIN_ASSERTION_TESTS[0]["code"]}],
        {"test_one": "not-a-line-list"})
    assert invalid_lines["ok"] is False
    assert invalid_lines["unmeasured_tests"] == ["test_one"]
    assert any("invalid executed line data" in item
               for item in invalid_lines["input_errors"])

    invalid_mapping = sc.executed_assertion_metrics(
        _MAIN_ASSERTION_TESTS, [1, 2, 3])
    assert invalid_mapping["ok"] is False
    assert invalid_mapping["execution_data_provided"] is True
    assert invalid_mapping["input_errors"] == [
        "per_test_executed_lines must be a mapping"]
    assert any("unsupported form" in item
               for item in invalid_mapping["assumptions"])
