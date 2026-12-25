"""Expanded hidden tests for LS1: registry, adapters, derived sets, catalog."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

EXPECTED_KIND = {
    "openalex": "paper", "arxiv": "paper", "semantic_scholar": "paper",
    "huggingface": "dataset", "zenodo": "dataset", "kaggle": "dataset",
    "dataverse": "dataset", "openml": "dataset", "datagov": "dataset",
    "datacite": "dataset", "wikipedia": "web", "websearch": "web",
    "catalog": "meta",
}

KIND_GROUPS = {
    kind: tuple(sorted(name for name, k in EXPECTED_KIND.items() if k == kind))
    for kind in sorted(set(EXPECTED_KIND.values()))
}


def _reg():
    return importlib.import_module("whack26.research.registry")


def _load_all():
    for name in EXPECTED_KIND:
        importlib.import_module(f"whack26.research.{name}")
    return _reg()


# --- SourceSpec -------------------------------------------------------------

def test_sourcespec_default_capabilities_is_empty_frozenset():
    reg = _reg()
    spec = reg.SourceSpec("example", "paper")
    assert spec.name == "example"
    assert spec.kind == "paper"
    assert isinstance(spec.capabilities, frozenset)
    assert spec.capabilities == frozenset()


@pytest.mark.parametrize(
    "field,value",
    [("name", "other"), ("kind", "dataset"), ("capabilities", frozenset({"x"}))],
)
def test_sourcespec_is_frozen(field, value):
    reg = _reg()
    spec = reg.SourceSpec("example", "paper")
    with pytest.raises(AttributeError):
        setattr(spec, field, value)


# --- registry public surface ------------------------------------------------

@pytest.mark.parametrize(
    "name",
    ["SourceSpec", "SOURCE_REGISTRY", "register_source", "sources_by_kind",
     "source_catalog"],
)
def test_registry_exposes_public_names(name):
    reg = _reg()
    assert hasattr(reg, name), f"registry.{name} is missing"


def test_source_registry_is_a_dict():
    reg = _load_all()
    assert isinstance(reg.SOURCE_REGISTRY, dict)


# --- source_catalog ---------------------------------------------------------

@pytest.mark.parametrize("name,kind", sorted(EXPECTED_KIND.items()))
def test_source_catalog_maps_name_to_kind(name, kind):
    reg = _load_all()
    catalog = reg.source_catalog()
    assert isinstance(catalog, dict)
    assert catalog.get(name) == kind


def test_source_catalog_exact_mapping():
    reg = _load_all()
    assert reg.source_catalog() == EXPECTED_KIND


def test_source_catalog_matches_registry_specs():
    reg = _load_all()
    assert reg.source_catalog() == {
        name: spec.kind for name, spec in reg.SOURCE_REGISTRY.items()
    }


def test_source_catalog_is_non_empty_dict():
    reg = _load_all()
    catalog = reg.source_catalog()
    assert isinstance(catalog, dict)
    assert len(catalog) == len(EXPECTED_KIND)


# --- sources_by_kind --------------------------------------------------------

@pytest.mark.parametrize("kind,expected", sorted(KIND_GROUPS.items()))
def test_sources_by_kind_exact_sorted_tuple(kind, expected):
    reg = _load_all()
    got = reg.sources_by_kind(kind)
    assert isinstance(got, tuple), f"sources_by_kind({kind!r}) is not a tuple"
    assert got == tuple(sorted(expected))


# --- adapter self-registration ---------------------------------------------

@pytest.mark.parametrize("name,kind", sorted(EXPECTED_KIND.items()))
def test_each_adapter_registers_itself(name, kind):
    reg = _load_all()
    spec = reg.SOURCE_REGISTRY.get(name)
    assert spec is not None, f"{name} is not registered"
    assert spec.name == name
    assert spec.kind == kind
    assert isinstance(spec.capabilities, frozenset)


@pytest.mark.parametrize("name,kind", sorted(EXPECTED_KIND.items()))
def test_duplicate_registration_rejected_for_registered_name(name, kind):
    reg = _load_all()
    with pytest.raises(ValueError):
        reg.register_source(name, kind)


@pytest.mark.parametrize(
    "name", ["openalex", "arxiv", "semantic_scholar"]
)
def test_paper_capabilities_exact(name):
    reg = _load_all()
    assert reg.SOURCE_REGISTRY[name].capabilities == frozenset({"year_filter"})


@pytest.mark.parametrize("name", ["wikipedia", "websearch"])
def test_web_capabilities_exact(name):
    reg = _load_all()
    assert reg.SOURCE_REGISTRY[name].capabilities == frozenset({"query_only"})


@pytest.mark.parametrize(
    "name",
    ["huggingface", "zenodo", "kaggle", "dataverse", "openml", "datagov",
     "datacite"],
)
def test_dataset_sources_do_not_claim_paper_or_web_capabilities(name):
    reg = _load_all()
    caps = reg.SOURCE_REGISTRY[name].capabilities
    assert "year_filter" not in caps
    assert "query_only" not in caps


def test_registry_contains_exactly_expected_sources():
    reg = _load_all()
    assert set(reg.SOURCE_REGISTRY) == set(EXPECTED_KIND)


# --- base derived source sets ----------------------------------------------

def test_paper_sources_exact():
    _load_all()
    base = importlib.import_module("whack26.research.base")
    assert set(base.PAPER_SOURCES) == set(KIND_GROUPS["paper"])


def test_dataset_sources_exact():
    _load_all()
    base = importlib.import_module("whack26.research.base")
    assert set(base.DATASET_SOURCES) == set(KIND_GROUPS["dataset"])


@pytest.mark.parametrize("name,kind", sorted(EXPECTED_KIND.items()))
def test_base_source_membership_matches_kind(name, kind):
    _load_all()
    base = importlib.import_module("whack26.research.base")
    in_paper = name in base.PAPER_SOURCES
    in_dataset = name in base.DATASET_SOURCES
    if kind == "paper":
        assert in_paper and not in_dataset
    elif kind == "dataset":
        assert in_dataset and not in_paper
    else:
        assert not in_paper and not in_dataset


# --- pipeline catalog -------------------------------------------------------

@pytest.mark.parametrize("name,kind", sorted(EXPECTED_KIND.items()))
def test_pipeline_source_catalog_entry_matches_registry(name, kind):
    reg = _load_all()
    pipe = importlib.import_module("whack26.research.pipeline")
    catalog = pipe.source_catalog()
    assert isinstance(catalog, dict)
    assert catalog.get(name) == kind
    assert catalog == reg.source_catalog()


# --- behaviour before adapters are imported ---------------------------------

def _run_python(code: str) -> None:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_base_sets_available_without_importing_adapters():
    _run_python(
        "from whack26.research import base\n"
        "assert set(base.PAPER_SOURCES) == {'openalex', 'arxiv', 'semantic_scholar'}\n"
        "assert set(base.DATASET_SOURCES) == {'huggingface', 'zenodo', 'kaggle', "
        "'dataverse', 'openml', 'datagov', 'datacite'}\n"
    )


def test_sources_by_kind_correct_before_adapters_import():
    _run_python(
        "from whack26.research import registry as r\n"
        "assert r.sources_by_kind('paper') == ('arxiv', 'openalex', 'semantic_scholar')\n"
        "assert r.sources_by_kind('dataset') == ('datacite', 'datagov', 'dataverse', "
        "'huggingface', 'kaggle', 'openml', 'zenodo')\n"
        "assert r.sources_by_kind('web') == ('websearch', 'wikipedia')\n"
        "assert r.sources_by_kind('meta') == ('catalog',)\n"
    )


def test_source_catalog_correct_before_adapters_import():
    _run_python(
        "from whack26.research import registry as r\n"
        "cat = r.source_catalog()\n"
        "assert len(cat) == 13\n"
        "assert cat['openalex'] == 'paper' and cat['arxiv'] == 'paper'\n"
        "assert cat['semantic_scholar'] == 'paper'\n"
        "assert cat['zenodo'] == 'dataset' and cat['datacite'] == 'dataset'\n"
        "assert cat['wikipedia'] == 'web' and cat['websearch'] == 'web'\n"
        "assert cat['catalog'] == 'meta'\n"
    )
