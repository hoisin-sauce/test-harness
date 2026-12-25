"""Metamorphic relations for LS1: the source capability registry.

The two source sets that already exist are invariants: deriving them from a
registry must not add, drop or reclassify a source.  Everything the requirement
adds (the registry, self-registration, the catalog) is a delta.
"""
from __future__ import annotations

import importlib

SOURCE_KIND = {
    "openalex": "paper",
    "arxiv": "paper",
    "semantic_scholar": "paper",
    "huggingface": "dataset",
    "zenodo": "dataset",
    "kaggle": "dataset",
    "dataverse": "dataset",
    "openml": "dataset",
    "datagov": "dataset",
    "datacite": "dataset",
    "wikipedia": "web",
    "websearch": "web",
    "catalog": "meta",
}

PAPER = frozenset({"openalex", "arxiv", "semantic_scholar"})
DATASET = frozenset({"huggingface", "zenodo", "kaggle", "dataverse",
                     "openml", "datagov", "datacite"})

# The design's intent, checked against the classification: an expected delta
# that already passes is a no-op requirement or a wrong relation.
EXPECTED_KIND = {
    "relation_paper_sources_are_unchanged": "invariant",
    "relation_dataset_sources_are_unchanged": "invariant",
    "relation_registry_exposes_its_api": "delta",
    "relation_every_adapter_registers_itself": "delta",
    "relation_duplicate_registration_is_rejected": "delta",
    "relation_sources_by_kind_is_sorted_and_complete": "delta",
    "relation_base_sets_match_the_registry": "delta",
    "relation_pipeline_exposes_the_catalog": "delta",
    "relation_capabilities_match_the_contract": "delta",
}


def _base():
    return importlib.import_module("whack26.research.base")


def _load_adapters() -> None:
    for name in SOURCE_KIND:
        try:
            importlib.import_module(f"whack26.research.{name}")
        except ModuleNotFoundError:
            pass


def relation_paper_sources_are_unchanged():
    """The paper set is part of the current contract, however it is derived."""
    assert set(_base().PAPER_SOURCES) == PAPER, _base().PAPER_SOURCES


def relation_dataset_sources_are_unchanged():
    """The dataset set is part of the current contract, however it is derived."""
    assert set(_base().DATASET_SOURCES) == DATASET, _base().DATASET_SOURCES


def relation_registry_exposes_its_api():
    """The registry module and its public surface exist."""
    reg = importlib.import_module("whack26.research.registry")
    for name in ("SourceSpec", "SOURCE_REGISTRY", "register_source",
                 "sources_by_kind", "source_catalog"):
        assert hasattr(reg, name), f"registry.{name} is missing"
    spec = reg.SourceSpec("x", "paper")
    assert spec.name == "x" and spec.kind == "paper"
    assert isinstance(spec.capabilities, frozenset), "capabilities must be immutable"


def relation_every_adapter_registers_itself():
    """Importing an adapter populates the registry with the right kind."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    got = {name: spec.kind for name, spec in reg.SOURCE_REGISTRY.items()}
    missing = set(SOURCE_KIND) - set(got)
    assert not missing, f"unregistered sources: {sorted(missing)}"
    wrong = {n: (got[n], kind) for n, kind in SOURCE_KIND.items() if got.get(n) != kind}
    assert not wrong, f"wrong kinds: {wrong}"


def relation_duplicate_registration_is_rejected():
    """A name can only be registered once."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    try:
        reg.register_source("arxiv", "paper")
    except ValueError:
        return
    raise AssertionError("duplicate registration was accepted")


def relation_sources_by_kind_is_sorted_and_complete():
    """Each kind returns a sorted tuple of exactly the registered names."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    for kind in sorted(set(SOURCE_KIND.values())):
        got = reg.sources_by_kind(kind)
        assert isinstance(got, tuple), f"sources_by_kind({kind}) is not a tuple"
        assert got == tuple(sorted(got)), f"sources_by_kind({kind}) is not sorted"
        expected = tuple(sorted(n for n, k in SOURCE_KIND.items() if k == kind))
        assert got == expected, (kind, got, expected)


def relation_base_sets_match_the_registry():
    """The legacy sets are now a view of the registry, not a second table."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    base = _base()
    assert set(reg.sources_by_kind("paper")) == set(base.PAPER_SOURCES)
    assert set(reg.sources_by_kind("dataset")) == set(base.DATASET_SOURCES)


def relation_pipeline_exposes_the_catalog():
    """pipeline.source_catalog() returns the registry mapping."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    pipe = importlib.import_module("whack26.research.pipeline")
    catalog = pipe.source_catalog()
    expected = {name: spec.kind for name, spec in reg.SOURCE_REGISTRY.items()}
    assert catalog == expected, (len(catalog), len(expected))
    assert catalog == reg.source_catalog()


def relation_capabilities_match_the_contract():
    """Adapters declare the capabilities required by the registry contract."""
    _load_adapters()
    reg = importlib.import_module("whack26.research.registry")
    for name in ("openalex", "arxiv", "semantic_scholar"):
        spec = reg.SOURCE_REGISTRY.get(name)
        assert spec is not None, f"{name} is not registered"
        assert "year_filter" in spec.capabilities, \
            f"{name} must declare capability 'year_filter' (got {sorted(spec.capabilities)})"
    for name in ("wikipedia", "websearch"):
        spec = reg.SOURCE_REGISTRY.get(name)
        assert spec is not None, f"{name} is not registered"
        assert "query_only" in spec.capabilities, \
            f"{name} must declare capability 'query_only' (got {sorted(spec.capabilities)})"
