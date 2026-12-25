"""Fifth gold white-box fixture: deterministic source routing.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold3.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it

ROUTER_SRC = '''\
"""Deterministic source routing.

SOURCE_RANK orders sources from most (3) to least (1) preferred.
CAPABILITIES lists the query features each source supports.

select_sources(query_kind, available, limit=None) returns a tuple of names:
- query_kind is normalised with str(query_kind).strip().lower().
  "paper" selects sources whose capabilities include "year_filter";
  "dataset" selects sources with no capabilities; any other kind selects
  nothing (an empty tuple).
- every entry of available is normalised with str(raw).strip().lower();
  names not in CAPABILITIES are ignored and duplicates collapse to one.
- matches are ordered by descending SOURCE_RANK, then by name ascending.
- limit=None keeps every match; otherwise at most max(0, limit) names.
"""
SOURCE_RANK = {"openalex": 3, "arxiv": 2, "zenodo": 1}
CAPABILITIES = {"openalex": ("year_filter",), "arxiv": ("year_filter",), "zenodo": ()}


def select_sources(query_kind, available, limit=None):
    kind = str(query_kind).strip().lower()
    if kind == "paper":
        wanted = {name for name, caps in CAPABILITIES.items() if "year_filter" in caps}
    elif kind == "dataset":
        wanted = {name for name, caps in CAPABILITIES.items() if not caps}
    else:
        return ()
    picked = []
    for raw in available:
        name = str(raw).strip().lower()
        if name in wanted and name not in picked:
            picked.append(name)
    picked.sort(key=lambda name: (-SOURCE_RANK.get(name, 0), name))
    if limit is not None:
        picked = picked[:max(0, limit)]
    return tuple(picked)
'''

ROUTER_INVARIANT = {
    "id": "G5",
    "statement": (
        "select_sources normalises query_kind and every available name with "
        "str(x).strip().lower(), maps 'paper' to sources whose CAPABILITIES "
        "include 'year_filter' and 'dataset' to sources with no capabilities "
        "(any other kind selects nothing), ignores unknown names and duplicates, "
        "orders matches by descending SOURCE_RANK then name ascending, truncates "
        "to max(0, limit) when limit is not None, and always returns a tuple"
    ),
    "target": "routerpkg.router:select_sources",
    "covers": ["select_sources", "SOURCE_RANK", "CAPABILITIES"],
}

ROUTER_CODE = '''\
from routerpkg.router import select_sources


def test_paper_selection_is_rank_ordered():
    got = select_sources("paper", ["zenodo", "arxiv", "openalex"])
    assert got == ("openalex", "arxiv")
    assert isinstance(got, tuple)


def test_dataset_selection_is_the_no_capability_sources():
    assert select_sources("dataset", ["openalex", "zenodo", "arxiv"]) == ("zenodo",)
    assert select_sources("dataset", ["openalex", "arxiv"]) == ()


def test_unknown_kind_and_unknown_sources():
    assert select_sources("mystery", ["openalex", "zenodo"]) == ()
    assert select_sources("", ["openalex"]) == ()
    assert select_sources("paper", ["dblp", "semanticscholar"]) == ()
    assert select_sources("paper", ["DBLP", " OpenAlex "]) == ("openalex",)


def test_names_are_normalised_and_deduplicated():
    assert select_sources("paper", [" arXiv ", "arxiv", "ARXIV"]) == ("arxiv",)
    assert select_sources("dataset", [" Zenodo", "zenodo"]) == ("zenodo",)


def test_limit_boundaries():
    avail = ["zenodo", "arxiv", "openalex"]
    assert select_sources("paper", avail) == ("openalex", "arxiv")
    assert select_sources("paper", avail, limit=0) == ()
    assert select_sources("paper", avail, limit=1) == ("openalex",)
    assert select_sources("paper", avail, limit=99) == ("openalex", "arxiv")
    assert select_sources("paper", avail, limit=-1) == ()
    assert select_sources("dataset", ["zenodo"], limit=0) == ()


_REF_RANK = {"openalex": 3, "arxiv": 2, "zenodo": 1}
_REF_CAPS = {"openalex": ("year_filter",), "arxiv": ("year_filter",), "zenodo": ()}


def _reference(query_kind, available, limit=None):
    kind = str(query_kind).strip().lower()
    if kind == "paper":
        wanted = [n for n, caps in _REF_CAPS.items() if "year_filter" in caps]
    elif kind == "dataset":
        wanted = [n for n, caps in _REF_CAPS.items() if not caps]
    else:
        return ()
    picked = []
    for raw in available:
        name = str(raw).strip().lower()
        if name in wanted and name not in picked:
            picked.append(name)
    picked.sort(key=lambda n: (-_REF_RANK.get(n, 0), n))
    if limit is not None:
        picked = picked[:max(0, limit)]
    return tuple(picked)


def test_matrix_property():
    kinds = ["paper", "PAPER", " dataset ", "dataset", "mystery", ""]
    pools = [
        [],
        ["openalex"],
        ["zenodo", "arxiv", "openalex"],
        ["arxiv", "arxiv", " ZENODO ", "unknown"],
        [" Zenodo ", "OpenAlex", "ARXIV"],
    ]
    for kind in kinds:
        for pool in pools:
            for limit in (None, -2, 0, 1, 2, 10):
                got = select_sources(kind, list(pool), limit=limit)
                want = _reference(kind, pool, limit)
                assert got == want, (kind, pool, limit, got, want)
'''

ROUTER_MUTATIONS = [
    {"description": "rank order ascending (least preferred first)",
     "edits": [{"path": "routerpkg/router.py",
                "find": "picked.sort(key=lambda name: (-SOURCE_RANK.get(name, 0), name))",
                "replace": "picked.sort(key=lambda name: (SOURCE_RANK.get(name, 0), name))"}]},
    {"description": "rank ignored, plain alphabetical order",
     "edits": [{"path": "routerpkg/router.py",
                "find": "picked.sort(key=lambda name: (-SOURCE_RANK.get(name, 0), name))",
                "replace": "picked.sort(key=lambda name: name)"}]},
    {"description": "paper filter inverted (selects no-capability sources)",
     "edits": [{"path": "routerpkg/router.py",
                "find": "if \"year_filter\" in caps",
                "replace": "if \"year_filter\" not in caps"}]},
    {"description": "dataset selects the year_filter sources",
     "edits": [{"path": "routerpkg/router.py",
                "find": "wanted = {name for name, caps in CAPABILITIES.items() if not caps}",
                "replace": "wanted = {name for name, caps in CAPABILITIES.items() if \"year_filter\" in caps}"}]},
    {"description": "unknown query kind falls back to paper",
     "edits": [{"path": "routerpkg/router.py",
                "find": "    else:\n        return ()",
                "replace": "    else:\n        wanted = {name for name, caps in CAPABILITIES.items() if \"year_filter\" in caps}"}]},
    {"description": "available names not case-folded",
     "edits": [{"path": "routerpkg/router.py",
                "find": "name = str(raw).strip().lower()",
                "replace": "name = str(raw).strip()"}]},
    {"description": "available names not stripped",
     "edits": [{"path": "routerpkg/router.py",
                "find": "name = str(raw).strip().lower()",
                "replace": "name = str(raw).lower()"}]},
    {"description": "duplicate available names kept",
     "edits": [{"path": "routerpkg/router.py",
                "find": "if name in wanted and name not in picked:",
                "replace": "if name in wanted:"}]},
    {"description": "unknown source names kept (capability filter dropped)",
     "edits": [{"path": "routerpkg/router.py",
                "find": "if name in wanted and name not in picked:",
                "replace": "if name not in picked:"}]},
    {"description": "limit off-by-one (drops one extra)",
     "edits": [{"path": "routerpkg/router.py",
                "find": "picked = picked[:max(0, limit)]",
                "replace": "picked = picked[:max(0, limit - 1)]"}]},
    {"description": "limit=0 treated as no limit",
     "edits": [{"path": "routerpkg/router.py",
                "find": "if limit is not None:",
                "replace": "if limit:"}]},
    {"description": "negative limit slices from the tail",
     "edits": [{"path": "routerpkg/router.py",
                "find": "picked = picked[:max(0, limit)]",
                "replace": "picked = picked[:limit]"}]},
    {"description": "returns a list instead of a tuple",
     "edits": [{"path": "routerpkg/router.py",
                "find": "return tuple(picked)",
                "replace": "return picked"}]},
    {"description": "query kind not case-folded",
     "edits": [{"path": "routerpkg/router.py",
                "find": "kind = str(query_kind).strip().lower()",
                "replace": "kind = str(query_kind)"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_router(tmp_path):
    ws = tmp_path / "routerws"
    (ws / "routerpkg").mkdir(parents=True)
    (ws / "routerpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "routerpkg" / "router.py").write_text(ROUTER_SRC, encoding="utf-8")
    invs = it.normalize_invariants([ROUTER_INVARIANT])
    payload = {"tests": [{"name": "test_router_white_box", "kind": "positive",
                          "code": ROUTER_CODE}],
               "mutations": ROUTER_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert r["coverage"]["target_reached"] is True
