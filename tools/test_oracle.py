"""Tests for tools/oracle.py against the real LS3 task.

Run from the tools directory with the gate interpreter (it has pytest):
    python -m pytest -q test_oracle.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import oracle  # noqa: E402

ROOT = TOOLS.parent
_REAL_BENCH = Path(r"Z:\ivy-harness\research\bench")
REPO = ROOT.parent / "whack-26"
if not REPO.exists():
    REPO = _REAL_BENCH / "whack-26"
_REAL_ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
_TASK_ROOT = ROOT / "buildchain" / "longscope"
if not _TASK_ROOT.exists():
    _TASK_ROOT = _REAL_ROOT / "buildchain" / "longscope"
TASK = _TASK_ROOT / "ls3"
RELATIONS = TASK / "relations.py"
CORPUS_SPEC = TASK / "corpus.json"
PY = REPO / ".venv" / "Scripts" / "python.exe"


def _copy_tree(dest: Path) -> Path:
    shutil.copytree(REPO / "whack26", dest / "whack26",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return dest


@pytest.fixture(scope="module")
def reference_tree(tmp_path_factory) -> Path:
    dest = _copy_tree(tmp_path_factory.mktemp("ref"))
    subprocess.run([str(PY), str(TASK / "reference" / "apply.py")], cwd=str(dest),
                   check=True, capture_output=True)
    return dest


@pytest.fixture(scope="module")
def broken_tree(tmp_path_factory) -> Path:
    """A plausible regression: the write path stops normalising the query."""
    dest = _copy_tree(tmp_path_factory.mktemp("broken"))
    cache = dest / "whack26" / "research" / "cache.py"
    src = cache.read_text(encoding="utf-8")
    replaced = src.replace("_normalize_query(query),\n                timestamp,",
                           "query,\n                timestamp,", 1)
    assert replaced != src, "fixture could not introduce the regression"
    cache.write_text(replaced, encoding="utf-8")
    return dest


@pytest.fixture(scope="module")
def prepared() -> dict:
    return oracle.prepare(REPO, RELATIONS, allow_error_delta=True)


@pytest.fixture(scope="module")
def corpus() -> dict:
    return oracle.record_corpus(REPO, CORPUS_SPEC)


# ---------------------------------------------------------------------------
# tautology check
# ---------------------------------------------------------------------------

def test_tautology_flags_identical_sides():
    issues = oracle.tautology_check(
        "def test_a():\n    assert cache.get(k) == cache.get(k)\n")
    errors = [i for i in issues if i["level"] == "error"]
    assert errors and "same" in errors[0]["why"]


def test_tautology_flags_constant_assert():
    issues = oracle.tautology_check("def test_a():\n    assert True\n")
    assert any(i["level"] == "error" and "constant" in i["why"] for i in issues)


def test_tautology_accepts_a_relation_between_different_inputs():
    issues = oracle.tautology_check(
        "def test_a():\n    assert cache.get(k1) == cache.get(k2)\n")
    assert not [i for i in issues if i["level"] == "error"]
    assert any(i["level"] == "warning" for i in issues)


def test_tautology_flags_expected_value_calling_the_unit():
    issues = oracle.tautology_check(
        "def test_a():\n    assert cache.get(k1) == cache.get(k2)\n",
        unit_names={"get"})
    assert any(i["level"] == "error" and "unit under test" in i["why"] for i in issues)


def test_tautology_flags_a_test_without_assertions():
    issues = oracle.tautology_check("def test_a():\n    cache.get(k)\n")
    assert any(i["level"] == "warning" and "no assertion" in i["why"] for i in issues)


def test_tautology_flags_a_syntax_error():
    issues = oracle.tautology_check("def test_a(:\n    pass\n")
    assert issues and issues[0]["level"] == "error"


def test_ls3_relations_are_not_tautological():
    issues = oracle.tautology_check(RELATIONS.read_text(encoding="utf-8"))
    assert not [i for i in issues if i["level"] == "error"], issues


TASKS = {
    "ls1": (2, 7),
    "ls2": (4, 5),
    "ls3": (5, 4),
}


@pytest.fixture(scope="module")
def task_sets(tmp_path_factory):
    """Baseline + reference classification for every task that ships relations."""
    out = {}
    for tid, expected in TASKS.items():
        task = _TASK_ROOT / tid
        ref = _copy_tree(tmp_path_factory.mktemp(tid))
        subprocess.run([str(PY), str(task / "reference" / "apply.py")], cwd=str(ref),
                       check=True, capture_output=True)
        task_meta = json.loads((task / "task.json").read_text(encoding="utf-8"))
        out[tid] = {"task": task, "ref": ref, "expected": expected,
                    "oracle": oracle.prepare(
                        REPO, task / "relations.py", ref,
                        allow_error_delta=bool(task_meta.get("oracle_allow_error_delta")))}
    return out


def test_every_task_classifies_and_the_reference_satisfies_it(task_sets):
    for tid, info in task_sets.items():
        gate = info["oracle"]["gate"]
        counts = gate["counts"]
        assert (counts["invariant"], counts["delta"]) == info["expected"], (tid, counts)
        assert gate["ok"], (tid, gate["invalid"])
        assert gate.get("mismatches") == [], (tid, gate.get("mismatches"))
        verdict = oracle.evaluate(info["ref"], info["oracle"], allow_unimplemented=False)["verdict"]
        assert verdict["ok"], (tid, verdict)


def test_every_task_relation_file_is_not_tautological(task_sets):
    for tid, info in task_sets.items():
        src = (info["task"] / "relations.py").read_text(encoding="utf-8")
        errors = [i for i in oracle.tautology_check(src, str(info["task"])) if i["level"] == "error"]
        assert not errors, (tid, errors)


# ---------------------------------------------------------------------------
# relation runner and classification gate
# ---------------------------------------------------------------------------

def test_discover_relations():
    names = oracle.discover_relations(RELATIONS)
    assert len(names) == 9
    assert names[0] == "relation_put_get_roundtrip"


def test_baseline_classification(prepared):
    kinds = {k: v["kind"] for k, v in prepared["classification"].items()}
    assert sum(1 for k in kinds.values() if k == "invariant") == 5
    assert sum(1 for k in kinds.values() if k == "delta") == 4
    assert prepared["gate"]["ok"]


def test_every_delta_passes_on_the_reference(reference_tree):
    ora = oracle.prepare(REPO, RELATIONS, reference_tree, allow_error_delta=True)
    assert ora["gate"]["ok"], ora["gate"]["invalid"]
    for rid, entry in ora["classification"].items():
        assert entry["reference"] == "pass", (rid, entry)
    verdict = oracle.evaluate(reference_tree, ora, allow_unimplemented=False)
    assert verdict["verdict"]["ok"], verdict["verdict"]
    assert not verdict["verdict"]["pending_deltas"]


def test_invariant_regression_is_detected(broken_tree, prepared):
    verdict = oracle.evaluate(broken_tree, prepared)["verdict"]
    failed = {f["id"] for f in verdict["invariant_failures"]}
    assert "relation_put_get_roundtrip" in failed
    assert not verdict["ok"]


def test_an_unimplemented_delta_is_pending_not_failing(broken_tree, prepared):
    verdict = oracle.evaluate(broken_tree, prepared)["verdict"]
    assert set(verdict["pending_deltas"]) == {
        "relation_schema_namespace_isolates_get",
        "relation_invalidate_matches_stored_source_only",
        "relation_invalidate_is_idempotent_and_scoped",
        "relation_invalidate_all_clears_every_row",
    }


def test_runner_reports_a_broken_relation_file(tmp_path):
    rel = tmp_path / "bad.py"
    rel.write_text("def relation_broken(:\n    pass\n", encoding="utf-8")
    res = oracle.run_relations(REPO, rel)
    assert res and all(v["status"] == "unclassified" for v in res.values())
    gate = oracle.prepare(REPO, rel)["gate"]
    assert not gate["ok"]
    assert gate["counts"]["unclassified"] >= 1


def test_an_expected_delta_that_already_passes_fails_the_gate(tmp_path):
    rel = tmp_path / "rel.py"
    rel.write_text(
        "EXPECTED_KIND = {'relation_always': 'delta'}\n"
        "def relation_always():\n"
        "    assert 1 + 1 == 2\n",
        encoding="utf-8")
    ora = oracle.prepare(REPO, rel)
    assert ora["classification"]["relation_always"]["kind"] == "invariant"
    assert ora["gate"]["mismatches"] == ["relation_always"]
    assert not ora["gate"]["ok"]


def test_final_gate_requires_the_deltas(prepared):
    verdict = oracle.evaluate(REPO, prepared, allow_unimplemented=False)["verdict"]
    assert not verdict["ok"]
    assert len(verdict["delta_failures"]) == 4


def test_an_invariant_broken_by_the_reference_is_invalid(tmp_path, reference_tree):
    rel = tmp_path / "rel.py"
    rel.write_text(
        "import importlib, inspect\n"
        "def relation_no_schema_kwarg():\n"
        "    c = importlib.import_module('whack26.research.cache')\n"
        "    assert 'schema' not in inspect.signature(c.ResearchCache.__init__).parameters\n",
        encoding="utf-8")
    ora = oracle.prepare(REPO, rel, reference_tree)
    assert ora["classification"]["relation_no_schema_kwarg"]["kind"] == "invalid"
    assert not ora["gate"]["ok"]


def test_a_delta_the_reference_does_not_deliver_is_invalid(tmp_path, reference_tree):
    rel = tmp_path / "rel.py"
    rel.write_text(
        "import importlib\n"
        "def relation_new_module_exists():\n"
        "    try:\n"
        "        importlib.import_module('whack26.research.does_not_exist')\n"
        "    except ModuleNotFoundError as exc:\n"
        "        raise AssertionError('module missing') from exc\n",
        encoding="utf-8")
    ora = oracle.prepare(REPO, rel, reference_tree)
    assert ora["classification"]["relation_new_module_exists"]["kind"] == "invalid"
    assert not ora["gate"]["ok"]


# ---------------------------------------------------------------------------
# golden corpus
# ---------------------------------------------------------------------------

def test_corpus_records_named_cases(corpus):
    assert corpus["ok"]
    assert [c["case"] for c in corpus["cases"]] == ["get-hit", "get-miss", "stats"]
    hit = corpus["cases"][0]["output"]
    assert hit["query"] == "a q"
    assert hit["fetched_at"] == "<ts>"
    assert hit["key"] == "<masked>", "the storage key must stay masked"


def test_corpus_replays_unchanged_on_baseline_and_reference(corpus, reference_tree):
    assert oracle.replay_corpus(REPO, corpus)["ok"]
    assert oracle.replay_corpus(reference_tree, corpus)["ok"]


def test_corpus_detects_a_regression_and_honours_an_allowed_delta(broken_tree, corpus):
    rep = oracle.replay_corpus(broken_tree, corpus)
    assert not rep["ok"]
    assert rep["regressions"] == ["get-hit"]
    allowed = oracle.replay_corpus(broken_tree, corpus, allow_delta=["get-hit"])
    assert allowed["ok"]
    assert allowed["deltas"] == ["get-hit"]


# ---------------------------------------------------------------------------
# adversarial loop
# ---------------------------------------------------------------------------

def test_loop_returns_satisfied_when_every_check_passes():
    result = oracle.adversarial_loop({"tests": ["A"]}, [lambda d: {"id": "c", "ok": True}])
    assert result["status"] == "satisfied"
    assert result["rounds"] == 1


def test_loop_repairs_a_failure():
    def check(d):
        return {"id": "coverage", "ok": d.get("n", 0) >= 2}

    def repair(d, failures):
        return {"n": d.get("n", 0) + 1}

    result = oracle.adversarial_loop({"n": 0}, [check], repair)
    assert result["status"] == "satisfied"
    assert result["design"] == {"n": 2}


def test_loop_escalates_a_swap_as_a_tradeoff():
    def coverage(d):
        return {"id": "coverage", "ok": "B" in d["tests"]}

    def consistency(d):
        return {"id": "consistency", "ok": "B" not in d["tests"]}

    def repair(d, failures):
        return {"tests": ["B"]} if "B" not in d["tests"] else {"tests": []}

    result = oracle.adversarial_loop({"tests": []}, [coverage, consistency], repair)
    assert result["status"] == "tradeoff"
    assert result["conflicts"]
    assert result["conflicts"][0]["a"] == "coverage"
    assert result["conflicts"][0]["b"] == "consistency"
    assert any(o["id"] == "accept-tradeoff" for o in result["options"])


def test_loop_detects_a_cycle():
    def check(d):
        return {"id": "coverage", "ok": False, "evidence": "never satisfied"}

    def repair(d, failures):
        return {"n": 0 if d.get("n") else 1}

    result = oracle.adversarial_loop({"n": 0}, [check], repair, max_rounds=4)
    assert result["status"] == "tradeoff"
    assert "cycled" in result["reason"]


def test_loop_stops_when_the_repair_changes_nothing():
    result = oracle.adversarial_loop(
        {"n": 0}, [lambda d: {"id": "c", "ok": False}], lambda d, f: dict(d))
    assert result["status"] == "tradeoff"
    assert "no change" in result["reason"]


def test_loop_carries_failure_evidence_into_the_tradeoff():
    def check(d):
        return {"id": "sufficiency", "item": "W2", "ok": False,
                "evidence": "expected 1, got 2"}

    result = oracle.adversarial_loop({"t": "x"}, [check], lambda d, f: {"t": "y"})
    assert result["status"] == "tradeoff"
    assert result["failures"][0]["evidence"] == "expected 1, got 2"
    assert any(o["fixes"] == ["sufficiency"] for o in result["options"])


def test_loop_reports_an_exhausted_budget():
    def check(d):
        return {"id": "coverage", "ok": d.get("n", 0) >= 99, "item": str(d.get("n", 0))}

    def repair(d, failures):
        return {"n": d.get("n", 0) + 1}

    result = oracle.adversarial_loop({"n": 0}, [check], repair, max_rounds=3)
    assert result["status"] == "tradeoff"
    assert "budget" in result["reason"]
    assert result["best_design"]["n"] == 2
