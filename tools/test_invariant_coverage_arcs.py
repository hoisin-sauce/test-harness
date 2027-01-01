"""CPU tests for generic body-line and branch/arc coverage helpers."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from harness.invariant.support import coverage_arcs as ca


def _write(ws: Path, rel: str, text: str) -> Path:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _trace_call(source: str, fn_name: str, arg: object) -> list[tuple[int, int]]:
    """Collect synthetic-target (prev_line, line) pairs for one call."""
    filename = "<synthetic_target>"
    code = compile(source, filename, "exec")
    namespace: dict = {}
    exec(code, namespace)
    pairs: list[tuple[int, int]] = []
    last_line: dict = {}

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != filename:
            return None
        if event == "line":
            current = frame.f_lineno
            previous = last_line.get(frame)
            if previous is not None and previous != current:
                pairs.append((previous, current))
            last_line[frame] = current
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        namespace[fn_name](arg)
    finally:
        sys.settrace(old)
    return pairs


def test_body_lines_exclude_headers_imports_decorators_and_docstrings():
    src = textwrap.dedent("""\
        import math

        VALUE = 1

        @staticmethod
        def add(x):
            \"\"\"doc\"\"\"
            return x + VALUE

        class Box:
            \"\"\"doc\"\"\"
            item = 1

            def get(self):
                # comment
                if self.item:
                    return 1
                return 0
    """)
    assert ca.body_executable_lines(src) == {8, 12, 16, 17, 18}

    headers_only = ca.body_coverage_from_source(
        src, {1, 2, 3, 4, 5, 6, 9, 10, 11, 14})
    assert headers_only["supported"] is True
    assert headers_only["body_executable"] == 5
    assert headers_only["body_covered"] == 0
    assert headers_only["body_ratio"] == 0.0
    assert headers_only["body_target_reached"] is False

    body_hit = ca.body_coverage_from_source(src, {8, 12, 16})
    assert body_hit["body_covered"] == 3
    assert body_hit["body_ratio"] == 0.6
    assert body_hit["body_target_reached"] is True

    dedented = "    def twice(x):\n        return x * 2\n"
    assert ca.body_executable_lines(dedented) == {2}
    straight = ca.static_branch_arcs(dedented)
    assert straight["supported"] is True
    assert straight["branches_total"] == 0

    branch = ca.branch_coverage_from_source(dedented, executed_lines=[2])
    assert branch["supported"] is True
    assert branch["mode"] == "line_fallback"
    assert branch["approximate"] is True
    assert branch["branches_total"] == 0
    assert branch["branch_ratio"] is None


def test_missing_unparseable_and_dynamic_sources_handled_safely(tmp_path):
    bad = ca.body_coverage_from_source("def broken(:\n    pass\n", [1, 2])
    assert bad["supported"] is False
    assert "parse" in bad["error"]
    assert bad["body_ratio"] is None and bad["body_target_reached"] is False

    assert ca.parse_target_source("def broken(:") is None
    assert ca.body_executable_lines(None) == set()
    assert ca.body_coverage_from_source(None, [1])["supported"] is False

    missing = ca.body_coverage_of_file(tmp_path / "absent_target.py", [1, 2])
    assert missing["supported"] is False
    assert missing["error"] == "missing target file"
    assert missing["body_target_reached"] is False

    broken_file = tmp_path / "broken_target.py"
    broken_file.write_text("class Nope(:\n", encoding="utf-8")
    assert ca.body_coverage_of_file(broken_file, [1])["supported"] is False
    assert ca.branch_coverage_of_file(broken_file, executed_lines=[1])[
        "supported"] is False

    dynamic = textwrap.dedent("""\
        def fill(namespace):
            exec("value = 1", namespace)
            return namespace["value"]
    """)
    assert ca.body_executable_lines(dynamic) == {2, 3}
    covered = ca.body_coverage_from_source(dynamic, [2, 3])
    assert covered["body_ratio"] == 1.0 and covered["body_target_reached"]
    assert ca.static_branch_arcs(dynamic)["supported"] is True
    assert ca.static_branch_arcs(dynamic)["branches_total"] == 0


def test_extract_arcs_from_trace_events_validation_and_bounds():
    events = [
        (2, 3), (3, 4), (4, 4), (0, 2), (2, 3), (2,),
        (None, 3), ("target.py", 5, 6), {"prev_line": 7, "line": 8},
        {"prev": "x", "line": 9}, (True, 2), "not-an-event",
    ]
    assert ca.extract_arcs_from_trace_events(events) == [
        (2, 3), (3, 4), (5, 6), (7, 8)]
    assert ca.extract_arcs_from_trace_events("bad") == []
    assert ca.extract_arcs_from_trace_events(None) == []
    assert ca.extract_arcs_from_trace_events(
        [(1, 2), (2, 3)], max_events=1) == [(1, 2)]


def test_if_elif_else_static_arcs_and_coverage_modes():
    src = textwrap.dedent("""\
        def choose(x, y):
            if x > 0:
                return 1
            elif y:
                return 2
            else:
                return 3
    """)
    static = ca.static_branch_arcs(src)
    assert static["supported"] is True
    assert static["approximate"] is True
    assert static["branches_total"] == 4
    triples = {(a["kind"], a["source"], a["target"])
               for a in static["arcs"]}
    assert triples == {
        ("if_true", 2, 3), ("if_false", 2, 4),
        ("if_true", 4, 5), ("if_false", 4, 7),
    }

    true_only = ca.branch_coverage_from_source(src, trace_events=[(2, 3)])
    assert true_only["mode"] == "arc" and true_only["approximate"] is False
    assert true_only["branches_total"] == 4
    assert true_only["branches_covered"] == 1
    assert true_only["branch_ratio"] == 0.25
    assert len(true_only["uncovered"]) == 3

    else_path = ca.branch_coverage_from_source(
        src, trace_events=[(2, 4), (4, 7)])
    assert else_path["branches_covered"] == 2
    assert else_path["branch_ratio"] == 0.5
    assert else_path["branch_target_reached"] is True

    full = ca.branch_coverage_from_source(
        src, trace_events=[(2, 3), (2, 4), (4, 5), (4, 7)])
    assert full["branches_covered"] == 4 and full["branch_ratio"] == 1.0

    empty_arcs = ca.branch_coverage_from_source(src, trace_events=[])
    assert empty_arcs["supported"] is True
    assert empty_arcs["mode"] == "arc"
    assert empty_arcs["branches_covered"] == 0
    assert empty_arcs["branch_ratio"] == 0.0
    assert empty_arcs["branch_target_reached"] is False

    line_only = ca.branch_coverage_from_source(src, executed_lines=[2, 4, 7])
    assert line_only["mode"] == "line_fallback"
    assert line_only["approximate"] is True
    assert line_only["branches_covered"] == 2
    assert line_only["branch_ratio"] == 0.5

    missing_data = ca.branch_coverage_from_source(src)
    assert missing_data["supported"] is False
    assert missing_data["mode"] == "missing_runtime"
    assert missing_data["branches_total"] == 4
    assert missing_data["branch_ratio"] is None
    assert len(missing_data["uncovered"]) == 4

    bad_events = ca.branch_coverage_from_source(src, trace_events="bad")
    assert bad_events["supported"] is False
    assert bad_events["error"] == "invalid trace events"
    assert bad_events["branches_total"] == 4

    bad_lines = ca.branch_coverage_from_source(
        src, executed_lines={"two": 2})
    assert bad_lines["supported"] is False
    assert bad_lines["error"] == "invalid executed lines"


def test_try_except_finally_loop_arcs_with_runtime_trace():
    src = textwrap.dedent("""\
        def classify(items):
            total = 0
            for item in items:
                try:
                    total += int(item)
                except ValueError:
                    total -= 1
                finally:
                    total += 2
            return total
    """)
    static = ca.static_branch_arcs(src)
    assert static["supported"] is True
    assert {a["kind"] for a in static["arcs"]} == {
        "for_enter", "for_exit", "except", "finally"}
    assert static["branches_total"] == 4

    normal_events = _trace_call(src, "classify", ["3"])
    normal = ca.branch_coverage_from_source(src, trace_events=normal_events)
    assert normal["mode"] == "arc" and normal["approximate"] is False
    assert normal["branches_total"] == 4
    assert normal["branches_covered"] == 3
    assert len(normal["uncovered"]) == 1
    assert "except" in normal["uncovered"][0]

    error_events = _trace_call(src, "classify", ["bad"])
    error = ca.branch_coverage_from_source(src, trace_events=error_events)
    assert error["branches_covered"] == 4
    assert error["branch_ratio"] == 1.0
    assert error["uncovered"] == []

    normal_lines = {line for pair in normal_events for line in pair}
    fallback = ca.branch_coverage_from_source(
        src, executed_lines=normal_lines)
    assert fallback["mode"] == "line_fallback"
    assert fallback["approximate"] is True
    assert fallback["branches_covered"] == 3


def test_with_and_multiline_boolop_arcs_conservative_same_line():
    src = textwrap.dedent("""\
        def combine(ctx, a, b):
            flag = (a
                    and b)
            with ctx:
                data = 1
            return flag, data
    """)
    static = ca.static_branch_arcs(src)
    assert {a["kind"] for a in static["arcs"]} == {
        "boolop_operand", "with_enter", "with_exit"}
    boolop = next(a for a in static["arcs"]
                  if a["kind"] == "boolop_operand")
    assert (boolop["source"], boolop["target"]) == (2, 3)

    arc_cov = ca.branch_coverage_from_source(
        src, trace_events=[(2, 3), (4, 5), (5, 6)])
    assert arc_cov["branches_covered"] == 3
    assert arc_cov["branch_ratio"] == 1.0

    line_cov = ca.branch_coverage_from_source(
        src, executed_lines=[2, 3, 4, 5, 6])
    assert line_cov["approximate"] is True
    assert line_cov["branches_covered"] == 3

    same_line = textwrap.dedent("""\
        def short(a, b):
            return a and b
    """)
    same_static = ca.static_branch_arcs(same_line)
    assert same_static["branches_total"] == 0
    assert same_static["omitted"]["same_line_boolop"] >= 1


def test_collect_target_files_generic_sources_and_escape(tmp_path):
    ws = tmp_path / "impl"
    ws.mkdir()
    _write(ws, "pkg/__init__.py", "")
    alpha = _write(
        ws, "pkg/alpha.py", "def one(x):\n    return x + 1\n")
    _write(ws, "pkg/beta.py",
           "def two(x):\n    if x:\n        return 1\n    return 0\n")
    outside = _write(tmp_path, "outside.py", "def nope():\n    return 0\n")

    contract = {
        "required_files": ["pkg/alpha.py", "../outside.py"],
        "exports": [
            {"module": "pkg.beta", "symbol": "two"},
            {"path": "pkg/alpha.py", "symbol": "one"},
        ],
    }
    invariants = [
        {"target": "pkg.alpha:one", "covers": ["two", "pkg.beta:two"]},
        {"target": "pkg:thing", "covers": ["../outside.py"]},
    ]
    files = ca.collect_target_files(
        workspace=ws, contract=contract, invariants=invariants,
        workspace_paths=["pkg/__init__.py", "../outside.py"],
        extra_targets=["pkg/alpha.py", str(alpha)])
    rels = [p.relative_to(ws.resolve()).as_posix() for p in files]
    assert rels == ["pkg/__init__.py", "pkg/alpha.py", "pkg/beta.py"]
    assert outside.resolve() not in {p.resolve() for p in files}

    missing = ca.collect_target_files(
        workspace=ws, workspace_paths=["pkg/gamma.py"])
    assert len(missing) == 1
    assert missing[0].relative_to(ws.resolve()).as_posix() == "pkg/gamma.py"
    assert missing[0].exists() is False

    assert ca.collect_target_files(
        workspace=tmp_path / "no_such_ws",
        workspace_paths=["pkg/alpha.py"]) == []


def test_merge_executed_maps_and_coverage_union_multi_file(tmp_path):
    ws = tmp_path / "impl"
    ws.mkdir()
    _write(ws, "pkg/__init__.py", "")
    alpha = _write(
        ws, "pkg/alpha.py", "def one(x):\n    return x + 1\n")
    beta = _write(
        ws, "pkg/beta.py",
        "def two(x):\n    if x:\n        return 1\n    return 0\n")

    merged = ca.merge_executed_maps([
        {"pkg/alpha.py": [2, 3]},
        {"pkg/alpha.py": [3, 4]},
        {str(alpha.resolve()): [2]},
        "not-a-map",
    ])
    assert merged["pkg/alpha.py"] == [2, 3, 4]
    assert merged[str(alpha.resolve())] == [2]

    merged_ws = ca.merge_executed_maps([
        {"pkg/alpha.py": [2, 3]},
        {"pkg/alpha.py": [3, 4]},
        {str(alpha.resolve()): [2]},
    ], workspace=ws)
    assert len(merged_ws) == 1
    assert next(iter(merged_ws.values())) == [2, 3, 4]

    targets = ca.collect_target_files(
        workspace=ws, contract={"exports": [
            {"module": "pkg.alpha"},
            {"module": "pkg.beta"},
        ]})
    result = ca.coverage_union(
        targets, [{"pkg/alpha.py": [2]}, {str(beta.resolve()): [2, 3]}],
        workspace=ws)
    assert result["targets"] == ["pkg/alpha.py", "pkg/beta.py"]
    alpha_rec = result["files"]["pkg/alpha.py"]
    assert alpha_rec["body_executable"] == 1
    assert alpha_rec["body_covered"] == 1
    assert alpha_rec["body_ratio"] == 1.0
    assert alpha_rec["body_target_reached"] is True
    beta_rec = result["files"]["pkg/beta.py"]
    assert beta_rec["body_executable"] == 3
    assert beta_rec["body_covered"] == 2
    assert beta_rec["body_ratio"] == 0.667
    assert beta_rec["body_target_reached"] is True
    assert result["union"]["body_executable"] == 4
    assert result["union"]["body_covered"] == 3
    assert result["union"]["body_ratio"] == 0.75
    assert result["all_targets_reached"] is True
    assert result["missing_targets"] == []
    assert result["errors"] == []

    partial = ca.coverage_union(
        targets, [{"pkg/alpha.py": [2]}], workspace=ws)
    assert partial["all_targets_reached"] is False
    assert partial["files"]["pkg/alpha.py"]["body_target_reached"] is True
    assert partial["files"]["pkg/beta.py"]["body_covered"] == 0
    assert partial["files"]["pkg/beta.py"]["body_target_reached"] is False
    assert partial["union"]["body_ratio"] == 0.25

    missing_target = ws / "pkg" / "missing.py"
    broken = _write(ws, "pkg/broken.py", "def broken(:\n    pass\n")
    with_missing = ca.coverage_union(
        list(targets) + [missing_target, broken],
        [{"pkg/alpha.py": [2], "pkg/beta.py": [2, 3, 4]}],
        workspace=ws)
    assert with_missing["missing_targets"] == ["pkg/missing.py"]
    assert with_missing["files"]["pkg/missing.py"]["missing"] is True
    assert with_missing["files"]["pkg/broken.py"]["supported"] is False
    assert with_missing["all_targets_reached"] is False
    assert any("pkg/missing.py" in err for err in with_missing["errors"])
    assert any("pkg/broken.py" in err for err in with_missing["errors"])

    invalid = ca.coverage_union(targets, ["not-a-map"], workspace=ws)
    assert any("invalid executed map entry" in err
               for err in invalid["errors"])
    assert invalid["all_targets_reached"] is False

    empty = ca.coverage_union([], [], workspace=ws)
    assert empty["targets"] == []
    assert empty["union"]["body_ratio"] is None
    assert empty["all_targets_reached"] is False
