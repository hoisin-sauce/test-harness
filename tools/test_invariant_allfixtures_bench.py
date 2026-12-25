"""CPU-only tests for buildchain/invariant_allfixtures_bench.py discovery."""
from __future__ import annotations

import importlib.util
from pathlib import Path

BENCH = (Path(__file__).resolve().parent.parent / "buildchain" /
         "invariant_allfixtures_bench.py")


def _load():
    spec = importlib.util.spec_from_file_location("allfix_bench_test", BENCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_discover_all_fourteen_gold_fixtures():
    m = _load()
    cases = m.discover_cases()
    ids = [c["id"] for c in cases]
    assert len(cases) == 14, ids
    assert set(ids) == {f"G{i}" for i in range(1, 15)}, ids
    for c in cases:
        assert c["tests"], c["id"]
        assert len(c["mutations"]) >= 8, (c["id"], len(c["mutations"]))
        assert c["files"].get(c["rel"]) == c["src"]
        pkg = c["rel"].split("/")[0]
        assert f"{pkg}/__init__.py" in c["files"]


def test_materialise_writes_isolated_workspaces(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(m, "WS_ROOT", tmp_path / "allws")
    cases = m.discover_cases()
    m.materialise(cases)
    for c in cases:
        ws = tmp_path / "allws" / c["id"]
        p = ws / c["rel"]
        assert p.is_file(), p
        assert p.read_text(encoding="utf-8") == c["src"]
        pkg = c["rel"].split("/")[0]
        assert (ws / pkg / "__init__.py").is_file()
        others = {o["rel"].split("/")[0] for o in cases if o["id"] != c["id"]}
        assert pkg not in others
