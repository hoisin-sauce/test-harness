"""Reference implementation for LS1 (applied inside a workspace copy)."""
from __future__ import annotations

import re
from pathlib import Path

WS = Path(".")
RES = WS / "whack26" / "research"

REGISTRY = '''"""Source capability registry.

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
'''

KIND = {
    "openalex": ("paper", {"year_filter"}),
    "arxiv": ("paper", {"year_filter"}),
    "semantic_scholar": ("paper", {"year_filter"}),
    "huggingface": ("dataset", {"pagination"}),
    "zenodo": ("dataset", {"pagination"}),
    "kaggle": ("dataset", {"pagination"}),
    "dataverse": ("dataset", {"pagination"}),
    "openml": ("dataset", {"pagination"}),
    "datagov": ("dataset", {"pagination"}),
    "datacite": ("dataset", {"pagination"}),
    "wikipedia": ("web", {"query_only"}),
    "websearch": ("web", {"query_only"}),
    "catalog": ("meta", {"query_only"}),
}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "registry.py").write_text(REGISTRY, encoding="utf-8")

    for name, (kind, caps) in KIND.items():
        p = RES / f"{name}.py"
        if not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        if f'_register_source("{name}"' in s:
            continue
        s = s.rstrip() + "\n\nfrom .registry import register_source as _register_source\n"
        s += f'_register_source("{name}", "{kind}", {sorted(caps)!r})\n'
        p.write_text(s, encoding="utf-8")

    # base: derive the sets lazily from the registry (adapters register on import)
    b = RES / "base.py"
    s = b.read_text(encoding="utf-8")
    s = re.sub(r"PAPER_SOURCES: frozenset\[str\] = frozenset\(\{.*?\}\)\n", "", s, flags=re.S)
    s = re.sub(r"DATASET_SOURCES: frozenset\[str\] = frozenset\(\n.*?\n\)\n", "", s, flags=re.S)
    tail = '''

from .registry import sources_by_kind as _sources_by_kind

PAPER_SOURCES: frozenset[str] = frozenset(_sources_by_kind("paper"))
DATASET_SOURCES: frozenset[str] = frozenset(_sources_by_kind("dataset"))
'''
    if "_sources_by_kind" not in s:
        s = s.rstrip() + "\n" + tail
    b.write_text(s, encoding="utf-8")

    # pipeline: expose the catalog
    p = RES / "pipeline.py"
    s = p.read_text(encoding="utf-8")
    if "def source_catalog(" not in s:
        s = s.rstrip() + '''


def source_catalog() -> dict[str, str]:
    """Expose the registry mapping for callers that plan over sources."""
    from .registry import source_catalog as _catalog
    return _catalog()
'''
    p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
