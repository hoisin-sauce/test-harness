from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls1\reference\apply.py")
s = p.read_text(encoding="utf-8")

start = s.index('REGISTRY = ')
end = s.index("KIND = {")
new = '''REGISTRY = \'\'\'"""Source capability registry.

`KINDS`/`CAPS` are the single source of truth for what each source is; adapters
register themselves at import time and are validated against it, and base
derives the legacy PAPER_SOURCES/DATASET_SOURCES sets from it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str                      # "paper" | "dataset" | "web" | "meta"
    capabilities: frozenset[str] = frozenset()


KINDS: dict[str, str] = {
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

CAPS: dict[str, frozenset[str]] = {
    "openalex": frozenset({"year_filter"}),
    "arxiv": frozenset({"year_filter"}),
    "semantic_scholar": frozenset({"year_filter"}),
    "wikipedia": frozenset({"query_only"}),
    "websearch": frozenset({"query_only"}),
    "catalog": frozenset({"query_only"}),
}

SOURCE_REGISTRY: dict[str, SourceSpec] = {}


def register_source(name: str, kind: str, capabilities: Iterable[str] = ()):
    """Register a source. Usable as a decorator or as a plain call."""
    expected = KINDS.get(name)
    if expected is None:
        raise ValueError(f"unknown source: {name}")
    if expected != kind:
        raise ValueError(f"kind mismatch for {name}: table={expected} got={kind}")
    if name in SOURCE_REGISTRY:
        raise ValueError(f"source already registered: {name}")
    caps = frozenset(capabilities) | CAPS.get(name, frozenset())
    SOURCE_REGISTRY[name] = SourceSpec(name, kind, caps)

    class _Keep:
        def __call__(self, cls):
            return cls

    return _Keep()


def sources_by_kind(kind: str) -> tuple[str, ...]:
    return tuple(sorted(n for n, k in KINDS.items() if k == kind))


def source_catalog() -> dict[str, str]:
    return dict(KINDS)
\'\'\'

'''
s = s[:start] + new + s[end:]

# base: derive from the table at import time (no import-order dependency)
s = s.replace('''    tail = \'\'\'

def __getattr__(name: str):
    """Derive the legacy sets from the registry on first access."""
    if name in ("PAPER_SOURCES", "DATASET_SOURCES"):
        from .registry import sources_by_kind
        return frozenset(sources_by_kind("paper" if name == "PAPER_SOURCES" else "dataset"))
    raise AttributeError(name)
\'\'\'
    if "__getattr__" not in s:
        s = s.rstrip() + "\\n" + tail''','''    tail = \'\'\'

from .registry import sources_by_kind as _sources_by_kind

PAPER_SOURCES: frozenset[str] = frozenset(_sources_by_kind("paper"))
DATASET_SOURCES: frozenset[str] = frozenset(_sources_by_kind("dataset"))
\'\'\'
    if "_sources_by_kind" not in s:
        s = s.rstrip() + "\\n" + tail''')

p.write_text(s, encoding="utf-8")
print("apply.py updated: canonical KINDS/CAPS, base derives at import")
