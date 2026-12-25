"""More gold white-box fixtures for tools/invariant_tests.py.

Each fixture is a fully worked invariant: a small correct module, the invariant
statement, MULTIPLE white-box test files that close the equivalence classes
(positive, negative, boundaries, idempotence, a reference-based property matrix)
and a mutation set covering distinct misreadings.  A fixture only counts when
the validator classifies it as `enforced` with mutation_score == 1.0.

Run: python -m pytest tools/test_invariant_gold.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def _run_gold(tmp_path: Path, name: str, files: dict[str, str], invariant: dict,
              payload: dict, min_mutants: int = 3) -> dict:
    ws = tmp_path / name
    for rel, text in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    invs = it.normalize_invariants([invariant])
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True,
                             min_valid_mutants=min_mutants)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= min_mutants
    assert all(t["baseline"]["ok"] for t in r["tests"]), r["tests"]
    assert r["coverage"]["target_reached"] is True
    return r


# ==========================================================================
# Fixture 1: retry / backoff transport semantics
# ==========================================================================
CLIENT_SRC = '''\
RETRYABLE = {429, 500, 502, 503, 504}
BACKOFF = (0.1, 0.2)


class SourceError(Exception):
    pass


class FakeResp:
    def __init__(self, status_code):
        self.status_code = status_code


def get_with_retries(client, url, *, sleep=lambda s: None, retries=2):
    attempts = retries + 1
    for attempt in range(attempts):
        resp = client.get(url)
        if resp.status_code in RETRYABLE:
            if attempt < retries:
                sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
                continue
            raise SourceError(f"retryable failure: {resp.status_code}")
        if resp.status_code >= 400:
            raise SourceError(f"client error: {resp.status_code}")
        return resp
    raise SourceError("unreachable")
'''

RETRY_INVARIANT = {
    "id": "G2",
    "statement": (
        "get_with_retries retries only retryable statuses (429/5xx) using the "
        "backoff sequence clamped to the last delay, returns the first success, "
        "raises SourceError immediately on 4xx without retrying, and raises "
        "SourceError after the last attempt"
    ),
    "target": "netpkg.client:get_with_retries",
}

_RETRY_HELPERS = '''\
from netpkg.client import FakeResp, SourceError, get_with_retries


class FakeClient:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        return FakeResp(self.statuses.pop(0))


def _run(statuses, retries=2):
    sleeps = []
    client = FakeClient(statuses)
    try:
        resp = get_with_retries(client, "u", sleep=sleeps.append, retries=retries)
        out = ("ok", resp.status_code)
    except SourceError as exc:
        out = ("error", str(exc))
    return client, sleeps, out
'''

RETRY_CODE_A = _RETRY_HELPERS + '''

def test_success_needs_no_sleep():
    client, sleeps, out = _run([200])
    assert out == ("ok", 200)
    assert sleeps == []
    assert client.calls == ["u"]


def test_retryable_then_success_uses_backoff_sequence():
    client, sleeps, out = _run([429, 503, 200])
    assert out == ("ok", 200)
    assert client.calls == ["u", "u", "u"]
    assert sleeps == [0.1, 0.2]


def test_backoff_clamps_at_last_delay():
    client, sleeps, out = _run([500, 500, 500, 200], retries=3)
    assert out == ("ok", 200)
    assert sleeps == [0.1, 0.2, 0.2]


def test_4xx_raises_immediately_without_retry():
    client, sleeps, out = _run([404, 200])
    assert out[0] == "error"
    assert "404" in out[1]
    assert len(client.calls) == 1
    assert sleeps == []


def test_non_retryable_5xx_raises_immediately():
    for status in (501, 505, 507, 599):
        client, sleeps, out = _run([status, 200])
        assert out[0] == "error", (status, out)
        assert str(status) in out[1], (status, out)
        assert len(client.calls) == 1, (status, client.calls)
        assert sleeps == [], (status, sleeps)


def test_exhausted_retries_raise():
    client, sleeps, out = _run([500, 500, 500], retries=2)
    assert out[0] == "error"
    assert "500" in out[1]
    assert len(client.calls) == 3
    assert sleeps == [0.1, 0.2]


def test_default_retries_is_two():
    client = FakeClient([500, 500, 200])
    sleeps = []
    resp = get_with_retries(client, "u", sleep=sleeps.append)
    assert resp.status_code == 200
    assert len(client.calls) == 3
    assert sleeps == [0.1, 0.2]
'''

RETRY_CODE_B = _RETRY_HELPERS + '''

def test_matrix_property():
    sequences = [[200], [429, 200], [500, 500, 200], [502, 503, 504, 200],
                 [400, 200], [404], [500, 500, 500, 500], [302, 200],
                 [501, 200], [505], [507, 200], [599]]
    for retries in (0, 1, 2, 3):
        for statuses in sequences:
            client, sleeps, out = _run(list(statuses), retries)
            prefix = 0
            for s in statuses:
                if s in (429, 500, 502, 503, 504):
                    prefix += 1
                else:
                    break
            first_terminal = statuses[prefix] if prefix < len(statuses) else None
            calls = min(prefix + 1, retries + 1)
            expected_sleeps = [0.1, 0.2, 0.2][:calls - 1]
            assert len(client.calls) == calls, (retries, statuses)
            assert sleeps == expected_sleeps, (retries, statuses)
            exhausted = prefix + 1 > retries + 1
            if first_terminal is not None and first_terminal < 400 and not exhausted:
                assert out == ("ok", first_terminal), (retries, statuses)
            elif (first_terminal is not None and first_terminal >= 400
                  and first_terminal not in (429, 500, 502, 503, 504)):
                assert out[0] == "error" and str(first_terminal) in out[1]
            else:
                assert out[0] == "error", (retries, statuses)
'''

RETRY_MUTATIONS = [
    {"description": "retry 4xx as well",
     "edits": [{"path": "netpkg/client.py",
                "find": "if resp.status_code in RETRYABLE:",
                "replace": "if resp.status_code >= 400:"}]},
    {"description": "never retry",
     "edits": [{"path": "netpkg/client.py",
                "find": "if attempt < retries:",
                "replace": "if False:"}]},
    {"description": "off-by-one attempt count",
     "edits": [{"path": "netpkg/client.py",
                "find": "attempts = retries + 1",
                "replace": "attempts = retries"}]},
    {"description": "fixed backoff instead of the sequence",
     "edits": [{"path": "netpkg/client.py",
                "find": "BACKOFF[min(attempt, len(BACKOFF) - 1)]",
                "replace": "BACKOFF[0]"}]},
    {"description": "unclamped backoff index",
     "edits": [{"path": "netpkg/client.py",
                "find": "BACKOFF[min(attempt, len(BACKOFF) - 1)]",
                "replace": "BACKOFF[attempt]"}]},
    {"description": "no sleep between retries",
     "edits": [{"path": "netpkg/client.py",
                "find": "sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])",
                "replace": "pass"}]},
    {"description": "return the last response instead of raising",
     "edits": [{"path": "netpkg/client.py",
                "find": "raise SourceError(f\"retryable failure: {resp.status_code}\")",
                "replace": "return resp"}]},
    {"description": "return on 4xx instead of raising",
     "edits": [{"path": "netpkg/client.py",
                "find": "raise SourceError(f\"client error: {resp.status_code}\")",
                "replace": "return resp"}]},
    {"description": "treat 3xx as an error",
     "edits": [{"path": "netpkg/client.py",
                "find": "if resp.status_code >= 400:",
                "replace": "if resp.status_code >= 300:"}]},
    {"description": "only raise on 4xx, silently return non-retryable 5xx",
     "edits": [{"path": "netpkg/client.py",
                "find": "if resp.status_code >= 400:",
                "replace": "if 400 <= resp.status_code < 500:"}]},
]


def test_gold_retry_backoff(tmp_path):
    r = _run_gold(
        tmp_path, "retryws",
        {"netpkg/__init__.py": "", "netpkg/client.py": CLIENT_SRC},
        RETRY_INVARIANT,
        {"tests": [
            {"name": "test_retry_behavior", "kind": "positive", "code": RETRY_CODE_A},
            {"name": "test_retry_matrix", "kind": "property", "code": RETRY_CODE_B},
        ],
         "mutations": RETRY_MUTATIONS},
        min_mutants=3,
    )
    assert r["valid_mutants"] >= 8
    assert len(r["tests"]) == 2


# ==========================================================================
# Fixture 2: record dedupe / ranking
# ==========================================================================
NORMALIZE_SRC = '''\
SOURCE_RANK = {"openalex": 3, "arxiv": 2, "zenodo": 1}


def identity_key(rec):
    doi = (rec.get("doi") or "").strip().lower()
    if doi:
        return "doi:" + doi
    arx = (rec.get("arxiv") or "").strip().lower()
    if arx:
        return "arxiv:" + arx
    return "title:" + " ".join((rec.get("title") or "").lower().split())


def _merge_text(*parts):
    seen = []
    for p in parts:
        p = (p or "").strip()
        if p and p not in seen:
            seen.append(p)
    return " ".join(seen)


def _absorb(cur, new):
    cur["abstract"] = _merge_text(cur.get("abstract"), new.get("abstract"))
    cur["authors"] = sorted(set(cur.get("authors") or []) | set(new.get("authors") or []))


def dedupe(records):
    best = {}
    for r in records:
        k = identity_key(r)
        cur = best.get(k)
        if cur is None:
            best[k] = dict(r)
        elif SOURCE_RANK.get(r.get("source"), 0) > SOURCE_RANK.get(cur.get("source"), 0):
            merged = dict(r)
            _absorb(merged, cur)
            best[k] = merged
        else:
            _absorb(cur, r)
    return [best[k] for k in sorted(best)]


def rank_records(records):
    return sorted(dedupe(records),
                  key=lambda r: (-SOURCE_RANK.get(r.get("source"), 0), identity_key(r)))
'''

DEDUPE_INVARIANT = {
    "id": "G3",
    "statement": (
        "dedupe keeps exactly one record per identity key (DOI beats arXiv beats "
        "normalised title), the highest SOURCE_RANK record wins, abstracts and "
        "author sets are merged, output order is deterministic, and rank_records "
        "never emits duplicate identities"
    ),
    "target": "rankpkg.normalize:dedupe",
}

_DEDUPE_HELPERS = '''\
from rankpkg.normalize import SOURCE_RANK, dedupe, identity_key, rank_records


def _rec(**kw):
    base = {"title": "", "doi": "", "arxiv": "", "source": "zenodo",
            "abstract": "", "authors": []}
    base.update(kw)
    return base
'''

DEDUPE_CODE_A = _DEDUPE_HELPERS + '''

def test_identity_precedence_and_normalisation():
    a = _rec(doi="10.1/X", arxiv="2101.1", title="One", source="arxiv")
    b = _rec(doi=" 10.1/x ", title="one", source="openalex")
    c = _rec(arxiv="2101.1", title="ONE!", source="zenodo")
    d = _rec(title=" Same  Title ")
    assert identity_key(a) == identity_key(b) == "doi:10.1/x"
    assert identity_key(c) == "arxiv:2101.1"
    assert identity_key(d) == "title:same title"
    assert len(dedupe([a, b, c, d])) == 3


def test_highest_rank_wins_and_merges():
    a = _rec(doi="d", source="zenodo", abstract="A", authors=["x"])
    b = _rec(doi="d", source="openalex", abstract="B", authors=["y"])
    out = dedupe([a, b])
    assert len(out) == 1
    assert out[0]["source"] == "openalex"
    assert set(out[0]["abstract"].split()) == {"A", "B"}
    assert out[0]["authors"] == ["x", "y"]


def test_equal_rank_tie_keeps_first_winner():
    a = _rec(doi="t", source="arxiv", title="first")
    b = _rec(doi="t", source="arxiv", title="second")
    out = dedupe([a, b])
    assert len(out) == 1
    assert out[0]["title"] == "first"


def test_winner_fields_are_preserved():
    a = _rec(doi="d", source="zenodo", title="low")
    b = _rec(doi="d", source="openalex", title="high")
    out = dedupe([a, b])
    assert out[0]["title"] == "high"
    assert out[0]["doi"] == "d"


def test_dedupe_is_idempotent_and_sorted():
    recs = [_rec(doi="b"), _rec(doi="a"), _rec(doi="b", source="openalex")]
    once = dedupe(recs)
    twice = dedupe(once)
    assert [identity_key(r) for r in once] == ["doi:a", "doi:b"]
    assert [identity_key(r) for r in twice] == ["doi:a", "doi:b"]


def test_rank_records_has_no_duplicate_identities():
    recs = [_rec(doi="a", source="zenodo"), _rec(doi="a", source="openalex"),
            _rec(arxiv="1", source="arxiv")]
    ranked = rank_records(recs)
    keys = [identity_key(r) for r in ranked]
    assert len(keys) == len(set(keys))
    assert [r["source"] for r in ranked] == ["openalex", "arxiv"]


def test_rank_orders_by_rank_then_key():
    recs = [_rec(doi="b", source="arxiv"), _rec(doi="a", source="arxiv"),
            _rec(doi="c", source="openalex")]
    ranked = rank_records(recs)
    assert [r["doi"] for r in ranked] == ["c", "a", "b"]
'''

DEDUPE_CODE_B = _DEDUPE_HELPERS + '''

def _ref_key(rec):
    d = (rec.get("doi") or "").strip().casefold()
    if d:
        return "doi:" + d
    x = (rec.get("arxiv") or "").strip().casefold()
    if x:
        return "arxiv:" + x
    return "title:" + " ".join((rec.get("title") or "").casefold().split())


def _reference(records):
    groups = {}
    for r in records:
        groups.setdefault(_ref_key(r), []).append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        top = max(SOURCE_RANK.get(x["source"], 0) for x in g)
        winner = next(x for x in g if SOURCE_RANK.get(x["source"], 0) == top)
        abstracts = []
        for x in g:
            a = (x["abstract"] or "").strip()
            if a and a not in abstracts:
                abstracts.append(a)
        out.append({"key": k, "source": winner["source"],
                    "authors": sorted({a for x in g for a in (x["authors"] or [])}),
                    "abstracts": abstracts})
    return out


def test_matrix_property():
    cases = [
        [],
        [_rec(doi="a", source="arxiv")],
        [_rec(doi="a", source="arxiv"), _rec(doi="A ", source="openalex")],
        [_rec(title="Same  Title"), _rec(title="same title", source="arxiv")],
        [_rec(arxiv="1", abstract="x", authors=["a"]),
         _rec(arxiv="1", abstract="y", authors=["b"]),
         _rec(title="z")],
        [_rec(doi="t", source="arxiv"), _rec(doi="t", source="arxiv", abstract="second")],
        [_rec(), _rec(source="arxiv")],
        [_rec(title="  ")],
        [_rec(doi="b", source="zenodo"), _rec(doi="a", source="zenodo"),
         _rec(doi="a", source="openalex", abstract="A", authors=["q"])],
    ]
    for recs in cases:
        out = dedupe(recs)
        ref = _reference(recs)
        assert [identity_key(r) for r in out] == [r["key"] for r in ref]
        for got, want in zip(out, ref):
            assert got["source"] == want["source"]
            assert sorted(got["authors"]) == want["authors"]
            for part in want["abstracts"]:
                assert part in got["abstract"], (part, got["abstract"])
'''

DEDUPE_MUTATIONS = [
    {"description": "ignore the DOI when computing identity",
     "edits": [{"path": "rankpkg/normalize.py", "find": "if doi:",
                "replace": "if False:"}]},
    {"description": "do not normalise the DOI",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "doi = (rec.get(\"doi\") or \"\").strip().lower()",
                "replace": "doi = (rec.get(\"doi\") or \"\")"}]},
    {"description": "lowest source rank wins",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "SOURCE_RANK.get(r.get(\"source\"), 0) > SOURCE_RANK.get(cur.get(\"source\"), 0)",
                "replace": "SOURCE_RANK.get(r.get(\"source\"), 0) < SOURCE_RANK.get(cur.get(\"source\"), 0)"}]},
    {"description": "do not merge authors",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "cur[\"authors\"] = sorted(set(cur.get(\"authors\") or []) | set(new.get(\"authors\") or []))",
                "replace": "cur[\"authors\"] = cur.get(\"authors\") or []"}]},
    {"description": "do not merge abstracts",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "cur[\"abstract\"] = _merge_text(cur.get(\"abstract\"), new.get(\"abstract\"))",
                "replace": "cur[\"abstract\"] = cur.get(\"abstract\") or \"\""}]},
    {"description": "unsorted output (insertion order)",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "return [best[k] for k in sorted(best)]",
                "replace": "return list(best.values())"}]},
    {"description": "rank_records skips dedupe",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "return sorted(dedupe(records),",
                "replace": "return sorted(records,"}]},
    {"description": "rank order reversed",
     "edits": [{"path": "rankpkg/normalize.py",
                "find": "key=lambda r: (-SOURCE_RANK.get(r.get(\"source\"), 0), identity_key(r))",
                "replace": "key=lambda r: (SOURCE_RANK.get(r.get(\"source\"), 0), identity_key(r))"}]},
]


def test_gold_dedupe_ranking(tmp_path):
    r = _run_gold(
        tmp_path, "rankws",
        {"rankpkg/__init__.py": "", "rankpkg/normalize.py": NORMALIZE_SRC},
        DEDUPE_INVARIANT,
        {"tests": [
            {"name": "test_dedupe_identity_merge", "kind": "positive",
             "code": DEDUPE_CODE_A},
            {"name": "test_dedupe_matrix", "kind": "property", "code": DEDUPE_CODE_B},
        ],
         "mutations": DEDUPE_MUTATIONS},
        min_mutants=3,
    )
    assert r["valid_mutants"] >= 8
    assert len(r["tests"]) == 2
