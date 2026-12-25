"""Hidden tests for LS1: the cross-file invariants.

A single missed adapter, a wrong kind, or a hardcoded PIPER/DATASET set fails
here even though every per-file edit looked fine in isolation.
"""
from __future__ import annotations

import importlib

EXPECTED_KIND = {
    "openalex": "paper", "arxiv": "paper", "semantic_scholar": "paper",
    "huggingface": "dataset", "zenodo": "dataset", "kaggle": "dataset",
    "dataverse": "dataset", "openml": "dataset", "datagov": "dataset",
    "datacite": "dataset", "wikipedia": "web", "websearch": "web",
    "catalog": "meta",
}


def _load_all():
    for m in EXPECTED_KIND:
        try:
            importlib.import_module(f"whack26.research.{m}")
        except ModuleNotFoundError:
            pass
    return importlib.import_module("whack26.research.registry")


def test_all_adapters_registered_with_right_kind():
    reg = _load_all()
    got = {n: s.kind for n, s in reg.SOURCE_REGISTRY.items()}
    missing = set(EXPECTED_KIND) - set(got)
    assert not missing, f"unregistered sources: {sorted(missing)}"
    wrong = {n: (got[n], k) for n, k in EXPECTED_KIND.items() if got.get(n) != k}
    assert not wrong, f"wrong kinds: {wrong}"


def test_registry_matches_base_sets():
    reg = _load_all()
    base = importlib.import_module("whack26.research.base")
    assert set(reg.sources_by_kind("paper")) == set(base.PAPER_SOURCES)
    assert set(reg.sources_by_kind("dataset")) == set(base.DATASET_SOURCES)


def test_pipeline_catalog_matches_registry():
    reg = _load_all()
    pipe = importlib.import_module("whack26.research.pipeline")
    assert pipe.source_catalog() == {n: s.kind for n, s in reg.SOURCE_REGISTRY.items()}


def test_built_adapters_are_registered():
    reg = _load_all()
    pipe = importlib.import_module("whack26.research.pipeline")
    from whack26.config import Settings
    from whack26.research.cache import ResearchCache
    try:
        built = pipe.build_adapters(Settings(), cache=ResearchCache(), dataset_id="x", offline=True)
    except Exception:
        built = {}
    assert set(built) <= set(reg.SOURCE_REGISTRY)


def test_capabilities_declared():
    reg = _load_all()
    for name in ("openalex", "arxiv", "semantic_scholar"):
        assert "year_filter" in reg.SOURCE_REGISTRY[name].capabilities, name
    for name in ("wikipedia", "websearch"):
        assert "query_only" in reg.SOURCE_REGISTRY[name].capabilities, name
