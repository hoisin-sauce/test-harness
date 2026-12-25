"""Visible tests for LS1: the registry API and the first wiring step.

These are available to the agent during execution; they cover the API shape and
one representative adapter, not the cross-file invariants (those are hidden).
"""
from __future__ import annotations

import importlib

import pytest


def test_registry_api_exists():
    reg = importlib.import_module("whack26.research.registry")
    assert hasattr(reg, "SOURCE_REGISTRY")
    assert hasattr(reg, "register_source")
    assert hasattr(reg, "sources_by_kind")
    assert hasattr(reg, "source_catalog")


def test_register_and_duplicate():
    reg = importlib.import_module("whack26.research.registry")
    with pytest.raises(ValueError):
        reg.register_source("openalex", "paper")


def test_one_adapter_registered():
    importlib.import_module("whack26.research.arxiv")
    reg = importlib.import_module("whack26.research.registry")
    assert "arxiv" in reg.SOURCE_REGISTRY
    assert reg.SOURCE_REGISTRY["arxiv"].kind == "paper"


def test_catalog_is_a_mapping():
    pipe = importlib.import_module("whack26.research.pipeline")
    cat = pipe.source_catalog()
    assert isinstance(cat, dict) and cat

def test_every_adapter_registers_with_capabilities():
    expected = {
        "openalex": ("paper", {"year_filter"}),
        "arxiv": ("paper", {"year_filter"}),
        "semantic_scholar": ("paper", {"year_filter"}),
        "huggingface": ("dataset", set()),
        "zenodo": ("dataset", set()),
        "kaggle": ("dataset", set()),
        "dataverse": ("dataset", set()),
        "openml": ("dataset", set()),
        "datagov": ("dataset", set()),
        "datacite": ("dataset", set()),
        "wikipedia": ("web", {"query_only"}),
        "websearch": ("web", {"query_only"}),
        "catalog": ("meta", set()),
    }
    for name in expected:
        importlib.import_module(f"whack26.research.{name}")
    reg = importlib.import_module("whack26.research.registry")
    for name, (kind, caps) in expected.items():
        spec = reg.SOURCE_REGISTRY[name]
        assert spec.kind == kind, name
        assert caps <= set(spec.capabilities), (name, spec.capabilities)
