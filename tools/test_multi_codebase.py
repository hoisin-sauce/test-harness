"""Multi-codebase and option-matrix tests for the harness tooling.

All tests are CPU-only and deterministic: synthetic repositories/files live in
``tmp_path`` and the real longscope tasks / whack-26 tree are only read.
No model server, GPU, network or cloud access is used.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import attempts  # noqa: E402
import design  # noqa: E402
import docs_builder as db  # noqa: E402
import gui_config as gc  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import oracle  # noqa: E402
import outcome  # noqa: E402
import repo_index as ri  # noqa: E402

ROOT = TOOLS.parent
_REAL_BENCH = Path(r"Z:\ivy-harness\research\bench")
REPO = ROOT.parent / "whack-26"
if not REPO.exists():
    REPO = _REAL_BENCH / "whack-26"
_REAL_ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
TASKS = ROOT / "buildchain" / "longscope"
if not TASKS.exists():
    TASKS = _REAL_ROOT / "buildchain" / "longscope"


@pytest.fixture(autouse=True)
def _isolate_harness_state(monkeypatch):
    for key in list(os.environ):
        if key.startswith("HARNESS_"):
            monkeypatch.delenv(key, raising=False)
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)
    ta._agent_log.reset()
    ta._events.configure(None, None)
    ta._DOC_LOCAL.__dict__.pop("warnings", None)
    yield
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)
    ta._agent_log.reset()
    ta._events.configure(None, None)
    ta._DOC_LOCAL.__dict__.pop("warnings", None)


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Synthetic codebases
# ---------------------------------------------------------------------------

ORBIT_ENGINE = '''"""Orbit engine module.

Honours ORBIT_MODE and the --orbit-debug flag.
"""
from dataclasses import dataclass

DEFAULT_LIMIT = 3
_PRIVATE_COUNT = 2


def helper(x: int, y: int = 2) -> int:
    """Add two numbers."""
    return x + y


@dataclass
class Engine:
    """Engine contract."""

    name: str
    retries: int = 1

    def start(self, *, force: bool = False) -> bool:
        """Start the engine."""
        return force or self.name == "go"

    async def fetch(self, key: str) -> str:
        """Fetch a value."""
        return key.upper()

    @property
    def label(self) -> str:
        """Return the label."""
        return self.name

    @label.setter
    def label(self, value: str) -> None:
        self.name = value
'''

ORBIT_UTIL = '''"""Orbit utilities.

Toggle JSON with --orbit-json; cache under ORBIT_CACHE_DIR.
"""
__all__ = ["collect", "Item"]

from dataclasses import dataclass


@dataclass
class Item:
    """A collected item."""
    key: str

    def describe(self) -> str:
        """Describe the item."""
        return self.key


async def collect(items, /, *, limit: int = 10, **opts):
    """Collect items."""
    values = list(items)
    return values[:limit]
'''

LEDGER_MODELS = '''from dataclasses import dataclass

__all__ = ["Entry", "StorageError", "Store"]

VERSION = "1.2"
_PRIVATE = 7
ENV_HINT = "LEDGER_HOME"
FLAG_HINT = "--strict-ledger"


@dataclass(frozen=True)
class Entry:
    """Entry contract."""

    key: str
    amount: int = 0


class StorageError(Exception):
    """Storage failure."""


class Store:
    """Store contract."""

    backend = "memory"

    def __init__(self, *, strict: bool = True, **extra):
        """Create the store."""
        self.strict = strict

    def put(self, entry, *, overwrite: bool = False):
        """Store an entry."""
        return entry

    async def flush(self) -> None:
        """Flush pending writes."""
        return None

    @staticmethod
    def create():
        """Create a store."""
        return Store()

    @classmethod
    def from_entries(cls, entries):
        """Build from entries."""
        return cls()

    @property
    def size(self) -> int:
        """Return the size."""
        return 0
'''

LEDGER_ROUTES = '''"""Ledger routes."""


async def handle(request, *args, limit=5, **options):
    """Handle a request."""
    return request


def parse_limit(raw, *, default: int = 10):
    """Parse a limit."""
    return default
'''

ORBIT_TEST_ENGINE = '''"""Engine tests."""
from orbit.core.engine import Engine, helper


def test_start_default():
    assert Engine("go").start() is True


def test_fetch_roundtrip():
    assert helper(1, 2) == 3
'''

ORBIT_TEST_UTIL = '''"""Utils tests."""
from orbit.util import Item, collect


def test_item_describe():
    assert Item("k").describe() == "k"


def test_collect_async():
    assert callable(collect)
'''

LEDGER_TEST_MODELS = '''from ledger.models import Entry, Store


def test_store_create():
    assert Store.create().size == 0


def test_store_put():
    e = Entry("a", 2)
    assert Store().put(e) is e


def test_entry_default():
    assert Entry("b").amount == 0
'''

LEDGER_TEST_ROUTES = '''from ledger.api.routes import parse_limit


def test_handle_async():
    assert callable(parse_limit)


def test_parse_limit():
    assert parse_limit("5") == 10
'''


def make_orbit(tmp_path: Path) -> Path:
    ws = tmp_path / "orbit_repo"
    _write(ws, "orbit/__init__.py",
           '"""Orbit package."""\nfrom .core.engine import Engine\n'
           '__all__ = ["Engine"]\n')
    _write(ws, "orbit/core/__init__.py", '"""Core subpackage."""\n')
    _write(ws, "orbit/core/engine.py", ORBIT_ENGINE)
    _write(ws, "orbit/core/legacy.py",
           '"""Legacy helpers."""\n\n\ndef duplicate(x):\n    return x\n\n\n'
           'def duplicate(x):\n    return x + 1\n\n\ndef _hidden():\n    return 0\n')
    _write(ws, "orbit/core/broken.py", "def broken(:\n    pass\n")
    _write(ws, "orbit/core/empty.py", "")
    _write(ws, "orbit/util.py", ORBIT_UTIL)
    _write(ws, "orbit/vendor/vendored.py",
           '"""Vendored."""\n\n\ndef vendored_only():\n    """Vendor only."""\n'
           '    return "vendor-only-marker"\n')
    _write(ws, "tests/test_engine.py", ORBIT_TEST_ENGINE)
    _write(ws, "tests/test_util.py", ORBIT_TEST_UTIL)
    _write(ws, "docs/README.md", "# Orbit\nORBIT_DOC_TOKEN\n")
    _write(ws, "scripts/run.sh", "#!/bin/sh\necho orbit\n")
    _write(ws, "pyproject.toml", '[project]\nname = "orbit"\n')
    _write(ws, "__pycache__/junk.py", "def junk():\n    return 1\n")
    _write(ws, ".venv/lib/noise.py", "def noise():\n    return 2\n")
    _write(ws, ".hidden/secret.py", "def secret():\n    return 3\n")
    return ws


def make_ledger(tmp_path: Path) -> Path:
    ws = tmp_path / "ledger_repo"
    _write(ws, "ledger/__init__.py", '"""Ledger package."""\n')
    _write(ws, "ledger/models.py", LEDGER_MODELS)
    _write(ws, "ledger/api/__init__.py", "")
    _write(ws, "ledger/api/routes.py", LEDGER_ROUTES)
    _write(ws, "ledger/broken.py", "class Broken(:\n")
    _write(ws, "ledger/empty.py", "")
    _write(ws, "tests/test_models.py", LEDGER_TEST_MODELS)
    _write(ws, "tests/test_routes.py", LEDGER_TEST_ROUTES)
    _write(ws, "docs/concepts.md", "# Ledger\nLEDGER_DOC_TOKEN\n")
    _write(ws, "config/settings.json", '{"mode": "strict"}\n')
    return ws


def make_whack_orbit_ws(tmp_path: Path) -> tuple[Path, dict]:
    ws = tmp_path / "orbit_harness"
    _write(ws, "whack26/__init__.py", '"""Whack package."""\n')
    _write(ws, "whack26/orbit/__init__.py", '"""Orbit subpackage."""\n')
    _write(ws, "whack26/orbit/engine.py", ORBIT_ENGINE)
    _write(ws, "whack26/orbit/util.py", ORBIT_UTIL)
    _write(ws, "tests/test_engine.py", ORBIT_TEST_ENGINE)
    _write(ws, "tests/test_util.py", ORBIT_TEST_UTIL)
    _write(ws, "docs/README.md", "# Orbit\nORBIT_DOC_TOKEN\n")
    task = {
        "id": "orbit-synthetic",
        "title": "Orbit synthetic task",
        "spec": [
            "Engine.fetch normalises keys before returning.",
            "collect limits items and accepts keyword options.",
            "Documentation notes the new helper in docs.",
        ],
        "required_files": [
            "whack26/orbit/engine.py",
            "whack26/orbit/newmod.py",
            "docs/README.md",
        ],
        "visible_test_paths": [
            "tests/test_engine.py",
            "tests/test_util.py",
            "tests/test_absent.py",
        ],
    }
    return ws, task


def make_whack_ledger_ws(tmp_path: Path) -> tuple[Path, dict]:
    ws = tmp_path / "ledger_harness"
    _write(ws, "whack26/__init__.py", '"""Whack package."""\n')
    _write(ws, "whack26/ledger/__init__.py", '"""Ledger subpackage."""\n')
    _write(ws, "whack26/ledger/models.py", LEDGER_MODELS)
    _write(ws, "whack26/ledger/api/__init__.py", "")
    _write(ws, "whack26/ledger/api/routes.py", LEDGER_ROUTES)
    _write(ws, "whack26/ledger/util.py",
           '"""Ledger utils."""\n\n\ndef known(x):\n    """Known utility."""\n'
           "    return x\n")
    _write(ws, "tests/test_models.py", LEDGER_TEST_MODELS)
    _write(ws, "tests/test_routes.py", LEDGER_TEST_ROUTES)
    task = {
        "id": "ledger-synthetic",
        "title": "Ledger synthetic task",
        "spec": [
            "Store.put records entries without dropping fields.",
            "handle returns the incoming request and parse_limit parses clicks.",
        ],
        "required_files": [
            "whack26/ledger/models.py",
            "whack26/ledger/api/routes.py",
        ],
        "visible_test_paths": ["tests/test_models.py", "tests/test_routes.py"],
    }
    return ws, task


TWIN_ALPHA_CORE = '''"""Alpha core module.

Uses ALPHA_MODE and --alpha-fast.
"""
from dataclasses import dataclass


@dataclass
class Record:
    """A record."""
    key: str
    value: int = 0


class Alpha:
    """Alpha service."""

    def __init__(self, mode: str = "safe", **extra):
        """Create alpha."""
        self.mode = mode

    def run(self, value: int = 1) -> int:
        """Run alpha."""
        return value

    @property
    def label(self) -> str:
        """Alpha label."""
        return self.mode


class ChildAlpha(Alpha):
    """Child alpha."""

    def extra(self) -> str:
        """Extra."""
        return "extra"


def helper(x: int) -> int:
    """Helper function."""
    return x + 1
'''

TWIN_ALPHA_EXTRA = '''"""Alpha extra."""
ALPHA_SECRET_MARKER = "alpha-extra-body-marker"


def extra_helper():
    """Extra helper."""
    return ALPHA_SECRET_MARKER
'''

TWIN_BETA_UTIL = '''"""Beta utilities.

Reads BETA_HOME and --beta-flag.
"""


class Beta:
    """Beta service."""

    def __init__(self, *, strict: bool = True):
        """Create beta."""
        self.strict = strict

    def reset(self) -> None:
        """Reset beta."""
        return None


async def fetch(url: str) -> str:
    """Fetch a URL."""
    return "beta-body-only-marker:" + url
'''

TWIN_TEST_ALPHA = '''from whack26.alpha.core import Alpha, ChildAlpha, helper


def test_alpha_run():
    a = Alpha(mode="fast")
    assert a.run() == 1


def test_alpha_property():
    assert hasattr(Alpha, "label")
    c = ChildAlpha()
    assert c.extra() == "extra"


def test_helper():
    assert helper(1) == 2
'''

TWIN_TEST_BETA = '''from whack26.beta.util import Beta


def test_beta_reset():
    b = Beta(strict=False)
    assert b.reset() is None


def test_alpha_imported_by_beta_tests():
    from whack26.alpha.core import helper
    assert helper(2) == 3
'''


def make_twin_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "twin"
    _write(ws, "whack26/__init__.py", '"""Twin harness fixture."""\n')
    _write(ws, "whack26/alpha/__init__.py", '"""Alpha package."""\n')
    _write(ws, "whack26/alpha/core.py", TWIN_ALPHA_CORE)
    _write(ws, "whack26/alpha/extra.py", TWIN_ALPHA_EXTRA)
    _write(ws, "whack26/beta/__init__.py", '"""Beta package."""\n')
    _write(ws, "whack26/beta/util.py", TWIN_BETA_UTIL)
    _write(ws, "tests/test_alpha.py", TWIN_TEST_ALPHA)
    _write(ws, "tests/test_beta.py", TWIN_TEST_BETA)
    _write(ws, "docs/guide.md", "# Guide\nTWIN_DOC_MARKER\n")
    return ws


def twin_task() -> dict:
    return {
        "id": "twin-ttl",
        "title": "Twin task",
        "spec": [
            "Alpha.run returns the value and Alpha.convert(value=2) is added.",
            "ChildAlpha.inherited_missing must exist.",
            "Beta constructor takes strict=.",
            "Beta constructor takes schema=.",
            "def make_contract(",
        ],
        "required_files": [
            "whack26/alpha/core.py",
            "whack26/beta/util.py",
        ],
        "visible_test_paths": ["tests/test_alpha.py", "tests/test_beta.py"],
        "phase_tests": ["tests/test_alpha.py"],
        "extra_context": ["docs/guide.md"],
        "phases": [
            {"id": 1, "goal": "alpha core", "files": ["whack26/alpha/core.py"]},
            {"id": 2, "goal": "alpha extra and beta", "files": [
                "whack26/alpha/extra.py", "whack26/beta/util.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "docs", "files": ["docs/guide.md"],
             "depends_on": [1]},
        ],
    }


def make_research_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "research_ws"
    _write(ws, "whack26/__init__.py", '"""Research fixture."""\n')
    _write(ws, "whack26/research/__init__.py", '"""Research package."""\n')
    for name in ("alpha", "beta", "gamma"):
        _write(ws, f"whack26/research/{name}.py",
               f'"""The {name} module."""\n\n\ndef {name}_fn():\n'
               f'    """Return marker."""\n    return "{name}"\n')
    _write(ws, "tests/test_alpha.py", "def test_alpha():\n    assert True\n")
    _write(ws, "tests/test_beta_mixed.py",
           "from whack26.research import alpha, beta\n\n"
           "def test_mixed():\n    assert True\n")
    _write(ws, "tests/test_import_dot.py",
           "import whack26.research.beta\n\n"
           "def test_beta():\n    assert True\n")
    for i in range(9):
        _write(ws, f"tests/test_gamma_{i}.py",
               "from whack26.research.gamma import gamma_fn\n\n"
               "def test_g():\n    assert gamma_fn() == 'gamma'\n")
    _write(ws, "tests/test_unrelated.py",
           "def test_unrelated():\n    assert True\n")
    return ws


# ===========================================================================
# repo_index.py across multiple synthetic codebases + real whack-26
# ===========================================================================

def test_repo_index_orbit_codebase_symbols_refs_and_duplicates(tmp_path):
    ws = make_orbit(tmp_path)
    res = ri.generate_index(ws)
    assert res["stats"]["modules"] == 8
    assert res["stats"]["tests"] == 2
    assert res["stats"]["files"] == 10
    assert res["stats"]["duplicate_defs"] == 1
    assert res["stats"]["env_refs"] == 2
    assert res["stats"]["flag_refs"] == 2
    modules = {m["path"]: m for m in res["modules"]}
    assert sorted(modules) == [
        "orbit/__init__.py", "orbit/core/__init__.py", "orbit/core/broken.py",
        "orbit/core/empty.py", "orbit/core/engine.py", "orbit/core/legacy.py",
        "orbit/util.py", "orbit/vendor/vendored.py",
    ]
    assert not any("__pycache__" in p or ".venv" in p or ".hidden" in p
                   for p in modules)

    engine = modules["orbit/core/engine.py"]
    assert engine["purpose"].startswith("Orbit engine module.")
    assert engine["public_exports"] == ["DEFAULT_LIMIT", "helper", "Engine"]
    assert engine["env_vars"] == ["ORBIT_MODE"]
    assert engine["flags"] == ["--orbit-debug"]
    assert engine["related_tests"] == ["tests/test_engine.py"]
    syms = {s["qualname"]: s for s in engine["symbols"]}
    assert syms["Engine"]["kind"] == "class"
    assert syms["Engine"]["decorators"] == ["dataclass"]
    assert "dataclass" in syms["Engine"]["signature"] or syms["Engine"]["signature"] == "class Engine"
    assert syms["Engine"]["contract"] == "Engine contract."
    assert syms["Engine.fetch"]["kind"] == "async_method"
    assert syms["Engine.fetch"]["signature"] == "async def fetch(self, key: str) -> str"
    assert syms["Engine.start"]["signature"].endswith(") -> bool")
    assert syms["helper"]["kind"] == "function"
    assert syms["helper"]["signature"] == "def helper(x: int, y: int=2) -> int"
    labels = [s for s in engine["symbols"] if s["name"] == "label"]
    assert len(labels) == 2
    assert not any(d["name"] == "label" for d in engine["duplicates"])

    util = modules["orbit/util.py"]
    assert util["public_exports"] == ["collect", "Item"]
    assert util["env_vars"] == ["ORBIT_CACHE_DIR"]
    assert util["flags"] == ["--orbit-json"]
    assert util["related_tests"] == ["tests/test_util.py"]
    util_syms = {s["qualname"]: s for s in util["symbols"]}
    assert util_syms["collect"]["kind"] == "async_function"
    assert util_syms["Item"]["decorators"] == ["dataclass"]
    assert util_syms["Item.describe"]["kind"] == "method"

    legacy = modules["orbit/core/legacy.py"]
    assert len(legacy["duplicates"]) == 1
    assert legacy["duplicates"][0]["name"] == "duplicate"
    assert legacy["duplicates"][0]["count"] == 2
    assert legacy["symbols"][0]["duplicate"] is True
    assert res["skeleton_md"].count("DUPLICATE") >= 2
    assert "def _hidden" not in res["skeleton_md"]
    assert "orbit/vendor/vendored.py" in res["skeleton_md"]
    assert "vendor-only-marker" not in res["skeleton_md"]
    assert "ERROR: SyntaxError" in res["skeleton_md"]
    assert "orbit/core/empty.py [lines empty]" in res["skeleton_md"]
    tests = {t["path"]: t for t in res["tests"]}
    assert tests["tests/test_engine.py"]["test_functions"] == [
        "test_start_default", "test_fetch_roundtrip"]


def test_repo_index_ledger_codebase_exports_and_async_signatures(tmp_path):
    ws = make_ledger(tmp_path)
    res = ri.generate_index(ws)
    modules = {m["path"]: m for m in res["modules"]}
    assert res["stats"]["modules"] == 6 and res["stats"]["tests"] == 2
    assert res["stats"]["env_refs"] == 1 and res["stats"]["flag_refs"] == 1
    models = modules["ledger/models.py"]
    assert models["public_exports"] == ["Entry", "StorageError", "Store"]
    assert models["env_vars"] == ["LEDGER_HOME"]
    assert models["flags"] == ["--strict-ledger"]
    assert models["related_tests"] == ["tests/test_models.py"]
    syms = {s["qualname"]: s for s in models["symbols"]}
    assert syms["Entry"]["decorators"] == ["dataclass(frozen=True)"]
    assert syms["Entry"]["public"] is True
    assert syms["StorageError"]["signature"] == "class StorageError(Exception)"
    assert syms["Store"]["signature"] == "class Store"
    assert syms["Store.put"]["signature"] == "def put(self, entry, *, overwrite: bool=False)"
    assert syms["Store.flush"]["kind"] == "async_method"
    assert syms["Store.create"]["decorators"] == ["staticmethod"]
    assert syms["Store.from_entries"]["decorators"] == ["classmethod"]
    assert "@staticmethod def create()" in res["skeleton_md"]
    routes = modules["ledger/api/routes.py"]
    route_syms = {s["qualname"]: s for s in routes["symbols"]}
    assert route_syms["handle"]["kind"] == "async_function"
    assert route_syms["handle"]["signature"] == (
        "async def handle(request, *args, limit=5, **options)")
    assert routes["related_tests"] == ["tests/test_routes.py"]
    broken = modules["ledger/broken.py"]
    assert broken["error"].startswith("SyntaxError:")
    assert modules["ledger/empty.py"]["line_range"] is None


def test_repo_index_generate_deterministic_and_skeleton_priority_exclude(tmp_path):
    ws = make_orbit(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    r1 = ri.generate_index(ws, out1)
    r2 = ri.generate_index(ws, out2)
    assert r1["fingerprint"] == r2["fingerprint"] == ri.workspace_hash(ws)
    assert (out1 / "symbol_index.json").read_bytes() == (
        out2 / "symbol_index.json").read_bytes()
    assert (out1 / "repo_skeleton.md").read_bytes() == (
        out2 / "repo_skeleton.md").read_bytes()
    assert ri.load_index(out1)["schema_version"] == ri.SCHEMA_VERSION
    assert ri.load_index(out1 / "symbol_index.json")["workspace"]["fingerprint"] == r1["fingerprint"]

    no_tests = ri.generate_index(ws, include_tests=False)
    assert no_tests["tests"] == [] and no_tests["fingerprint"] != r1["fingerprint"]
    skipped = ri.generate_index(ws, skip_dirs=["vendor"])
    assert [m["path"] for m in skipped["modules"]] == [
        m["path"] for m in r1["modules"] if "vendor" not in m["path"]]
    assert skipped["fingerprint"] != r1["fingerprint"]

    rendered = ri.render_skeleton(
        r1["symbol_index"],
        priority_paths=["orbit/vendor/vendored.py", "orbit/util.py"],
        exclude_paths=["orbit/core/broken.py", "tests/test_engine.py"],
    )
    assert "## orbit/core/broken.py" not in rendered
    assert "- tests/test_engine.py [lines" not in rendered
    assert rendered.index("orbit/util.py") < rendered.index("orbit/vendor/vendored.py")
    assert rendered.index("orbit/vendor/vendored.py") < rendered.index("orbit/core/engine.py")
    cut = ri.render_skeleton(r1["symbol_index"], max_chars=180)
    assert "skeleton truncated to fit the context budget" in cut
    assert len(cut) <= 201


def test_repo_index_find_symbol_read_format_across_two_roots(tmp_path):
    orbit, ledger = make_orbit(tmp_path), make_ledger(tmp_path)
    oi, li = ri.generate_index(orbit), ri.generate_index(ledger)

    hits = ri.find_symbol(oi, "fetch")
    assert hits and hits[0]["path"] == "orbit/core/engine.py"
    assert hits[0]["qualname"] == "Engine.fetch" and hits[0]["kind"] == "async_method"
    assert [h["qualname"] for h in ri.find_symbol(oi, "Engine", kind="class", exact=True)] == ["Engine"]
    assert ri.find_symbol(oi, "test_item_describe", include_tests=False) == []
    test_hits = ri.find_symbol(oi, "test_item_describe", include_tests=True)
    assert test_hits and test_hits[0]["path"] == "tests/test_util.py"
    assert test_hits[0]["is_test"] is True
    assert ri.find_symbol(oi, "Engine", path="orbit/util.py") == []

    assert [h["qualname"] for h in ri.find_symbol(li, "Store.put", exact=True)] == ["Store.put"]
    assert [h["qualname"] for h in ri.find_symbol(li, "handle", kind="async_function")] == ["handle"]
    assert ri.find_symbol(li, "store", path="ledger\\models.py")
    assert ri.find_symbol(li, "parse_limit", path="ledger/api/routes.py", exact=True)
    assert ri.find_symbol(li, "no_such_symbol_xyz") == []
    assert ri.find_symbol(li, "e", limit=2) and len(ri.find_symbol(li, "e", limit=2)) == 2

    # Every indexed symbol range reads back the exact live source lines.
    for ws, idx in ((orbit, oi), (ledger, li)):
        for mod in idx["modules"]:
            if mod.get("error") or not mod.get("line_range"):
                continue
            src = (ws / mod["path"]).read_text(encoding="utf-8").splitlines()
            for sym in mod["symbols"]:
                s, e = sym["line_range"]
                got = ri.read_range(ws, mod["path"], s, e)
                assert got["text"] == "\n".join(src[s - 1:e])
    # Non-Python docs are readable too, and empty/error edges are handled.
    md = ri.read_range(orbit, "docs/README.md", 1, 2)
    assert "ORBIT_DOC_TOKEN" in md["text"]
    empty = ri.read_range(orbit, "orbit/core/empty.py", 1, 5)
    assert empty["text"] == "" and empty["total_lines"] == 0
    assert "empty file" in ri.format_range(orbit, "orbit/core/empty.py", 1, 2)
    block = ri.format_range(ledger, "ledger/models.py", 1, 4)
    assert "CURRENT ledger/models.py lines 1-4" in block
    assert "from dataclasses import dataclass" in block
    assert "truncated" in ri.format_range(orbit, "orbit/core/engine.py", 1, 99, max_lines=2)
    with pytest.raises(FileNotFoundError):
        ri.read_range(orbit, "orbit/missing.py", 1, 2)
    with pytest.raises(ValueError):
        ri.read_range(orbit, "../outside.py", 1, 2)
    assert "READ RANGE ERROR" in ri.format_range(orbit, "orbit/missing.py", 1, 2)


def test_repo_index_grep_across_codebases_filters_and_limits(tmp_path):
    orbit, ledger = make_orbit(tmp_path), make_ledger(tmp_path)
    limited = ri.grep_matches(orbit, "def ", max_hits=3)
    assert len(limited["matches"]) == 3 and limited["truncated"] is True
    assert "truncated at 3 hits" in ri.grep_repo(orbit, "def ", max_hits=3)
    # Non-Python files are not part of the indexed grep surface.
    assert ri.grep_matches(orbit, "ORBIT_DOC_TOKEN")["matches"] == []
    assert ri.grep_matches(ledger, "LEDGER_DOC_TOKEN")["matches"] == []
    assert ri.grep_matches(ledger, "LEDGER_HOME")["matches"][0]["path"] == "ledger/models.py"
    assert ri.grep_matches(orbit, "orbit_mode", case_sensitive=True)["matches"] == []
    assert ri.grep_matches(orbit, "orbit_mode", case_sensitive=False)["matches"]
    dups = ri.grep_matches(orbit, "def duplicate", regex=False, include_tests=False)
    assert len(dups["matches"]) == 2
    assert all(m["path"] == "orbit/core/legacy.py" for m in dups["matches"])
    assert ri.grep_matches(orbit, "vendored_only", skip_dirs=["vendor"])["matches"] == []
    assert ri.grep_matches(orbit, "vendored_only")["matches"]
    assert ri.grep_matches(orbit, "def ", include_tests=False)["matches"]
    assert all(not m["path"].startswith("tests/")
               for m in ri.grep_matches(orbit, "assert", include_tests=False)["matches"])
    bad_rx = ri.grep_matches(orbit, "[")  # invalid regex falls back to literal
    assert bad_rx["pattern"] == "[" and bad_rx["matches"]
    assert ri.grep_repo(ledger, "NO_SUCH_TOKEN") == ""


def test_repo_index_fingerprint_matrix_across_roots(tmp_path):
    orbit, ledger = make_orbit(tmp_path), make_ledger(tmp_path)
    o_fp = ri.workspace_fingerprint(orbit)
    l_fp = ri.workspace_fingerprint(ledger)
    assert o_fp["hash"] != l_fp["hash"]
    assert o_fp["module_count"] == 8 and o_fp["test_count"] == 2
    assert l_fp["module_count"] == 6 and l_fp["test_count"] == 2
    assert o_fp["file_count"] == 10
    paths = [f["path"] for f in o_fp["files"]]
    assert paths == sorted(paths)
    by_path = {f["path"]: f for f in o_fp["files"]}
    assert by_path["orbit/core/engine.py"]["line_count"] == len(
        ORBIT_ENGINE.splitlines())
    h = o_fp["hash"]
    _write(orbit, "docs/README.md", "# Changed docs only\n")
    assert ri.workspace_hash(orbit) == h
    _write(orbit, "orbit/core/engine.py", ORBIT_ENGINE + "\n# changed\n")
    assert ri.workspace_hash(orbit) != h
    assert ri.workspace_hash(orbit, include_tests=False) != ri.workspace_hash(orbit)
    assert ri.workspace_fingerprint(orbit, include_tests=False)["test_count"] == 0
    assert ri.workspace_hash(orbit) != ri.workspace_hash(orbit, skip_dirs=["vendor"])
    missing = tmp_path / "missing_root"
    m_fp = ri.workspace_fingerprint(missing)
    assert m_fp["file_count"] == 0 and m_fp["module_count"] == 0
    assert m_fp["hash"] == ri.workspace_hash(missing)


def test_repo_index_cli_multiple_roots_and_options(tmp_path, capsys):
    orbit, ledger = make_orbit(tmp_path), make_ledger(tmp_path)
    out = tmp_path / "cli_orbit"
    rc = ri.main(["--ws", str(orbit), "--out-dir", str(out), "--no-tests",
                  "--skip-dir", "vendor", "--fingerprint"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "indexed 7 modules, 0 tests" in text
    assert "wrote" in text and "repo_skeleton.md" in text
    assert "fingerprint " in text and '"module_count": 7' in text
    assert (out / "symbol_index.json").exists()

    rc = ri.main(["--ws", str(ledger), "--find-symbol", "Store.put",
                  "--grep", "LEDGER_HOME", "--max-hits", "2"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "method Store.put" in text and "ledger/models.py" in text
    assert 'ENV_HINT = "LEDGER_HOME"' in text

    rc = ri.main(["--ws", str(orbit), "--read-range", "orbit/core/engine.py:1-3"])
    assert rc == 0
    assert "Orbit engine module" in capsys.readouterr().out

    assert ri.main(["--ws", str(tmp_path / "missing")]) == 2
    assert "workspace not found" in capsys.readouterr().err
    assert ri.main(["--ws", str(orbit), "--read-range", "bad-spec"]) == 2
    assert "expected path:start-end" in capsys.readouterr().err


def test_repo_index_real_whack26_read_only():
    assert REPO.is_dir()
    before = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "whack26").rglob("*.py"))
    res = ri.generate_index(REPO, write=False)
    after = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "whack26").rglob("*.py"))
    assert before == after
    assert res["fingerprint"] == ri.workspace_hash(REPO)
    assert res["stats"]["modules"] >= 50 and res["stats"]["tests"] >= 50
    assert all(not p.startswith(".venv/") and "__pycache__" not in p
               for p in (m["path"] for m in res["modules"]))
    hits = ri.find_symbol(res, "ResearchCache", kind="class", exact=True)
    assert hits and hits[0]["path"] == "whack26/research/cache.py"
    assert "whack26/research/cache.py" in res["skeleton_md"]
    assert "class ResearchCache" in res["skeleton_md"]
    block = ri.format_range(REPO, "whack26/research/cache.py", 1, 3)
    assert "CURRENT whack26/research/cache.py lines 1-3" in block
    assert "SQLite cache" in block


# ===========================================================================
# docs_builder.py across multiple synthetic packages and output formats
# ===========================================================================

def test_docs_builder_orbit_dataclasses_async_and_qt_fragments(tmp_path):
    ws = make_orbit(tmp_path)
    data = db.analyze_repo(ws, "orbit", "Orbit Docs")
    mods = {m["path"]: m for m in data["modules"]}
    assert data["stats"]["modules"] == 8
    assert "orbit/vendor/vendored.py" in mods
    assert not any("__pycache__" in p for p in mods)
    engine = mods["orbit/core/engine.py"]
    assert engine["generated"] is False and engine["doc"].startswith("Orbit engine module.")
    classes = {c["name"]: c for c in engine["classes"]}
    eng = classes["Engine"]
    assert eng["generated"] is False and eng["doc"] == "Engine contract."
    assert eng["signature"] == "class Engine"
    assert eng["decorators"] == ["dataclass"]
    assert [(f["name"], f["type"], f["default"]) for f in eng["fields"]] == [
        ("name", "str", ""), ("retries", "int", "1")]
    methods = {m["name"]: m for m in eng["methods"]}
    assert methods["fetch"]["async"] is True
    assert methods["fetch"]["signature"] == "async def fetch(self, key: str) -> str"
    assert methods["fetch"]["generated"] is False and methods["fetch"]["summary"] == "Fetch a value."
    assert any("property" in m["decorators"]
               for m in eng["methods"] if m["name"] == "label")
    assert methods["start"]["parameters"][-1]["kind"] == "keyword-only"
    funcs = {f["name"]: f for f in engine["functions"]}
    assert funcs["helper"]["signature"] == "def helper(x: int, y: int = 2) -> int"
    assert funcs["helper"]["returns"] == "int"

    util = mods["orbit/util.py"]
    item = next(c for c in util["classes"] if c["name"] == "Item")
    assert item["generated"] is False and item["fields"][0]["name"] == "key"
    collect = next(f for f in util["functions"] if f["name"] == "collect")
    assert collect["async"] is True and collect["summary"] == "Collect items."
    assert [(p["name"], p["kind"]) for p in collect["parameters"]] == [
        ("items", "positional"), ("limit", "keyword-only"), ("**opts", "kwarg")]
    broken = mods["orbit/core/broken.py"]
    assert broken["parse_error"].startswith("SyntaxError:")
    assert broken["summary"].startswith("Module orbit/core/broken.py could not be parsed")
    assert mods["orbit/core/empty.py"]["summary"].endswith("exposes no public definitions.")
    assert "orbit.core.engine" in {m["module"] for m in data["modules"]}

    # Static HTML, Markdown and Qt fragments for different themes.
    qdark = db.render_qt_module_html(engine, "dark")
    qlight = db.render_qt_module_html(engine, "light")
    qcontrast = db.render_qt_module_html(engine, "contrast")
    assert "#1e1e1e" in qdark and "#ffffff" in qlight and "#000000" in qcontrast
    assert len({qdark, qlight, qcontrast}) == 3
    assert "async def fetch" in qdark and "Engine contract." in qdark
    assert "Parse problem" in db.render_qt_module_html(broken, "dark")
    method_html = db.render_qt_symbol_html(engine, "orbit.core.engine.Engine.fetch", "light")
    assert "Fetch a value." in method_html and "Other methods on Engine" in method_html
    assert "Other methods" not in db.render_qt_symbol_html(
        engine, "orbit.core.engine.helper", "dark")
    # Unknown symbol id falls back to the module view.
    assert "Module source" in db.render_qt_symbol_html(engine, "missing.symbol", "dark")
    # Static renderer keeps HTML escaping for source content.
    _write(ws, "orbit/core/html.py",
           '"""HTML doc."""\n\ndef tag():\n    return "<script>alert(1)</script>"\n')
    data2 = db.analyze_repo(ws, "orbit", "Orbit Docs")
    html = db.render_site_html(data2)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html


def test_docs_builder_ledger_styles_errors_constants_and_params(tmp_path):
    ws = make_ledger(tmp_path)
    data = db.analyze_repo(ws, "ledger", "Ledger Reference")
    assert data["stats"]["modules"] == 6
    assert data["stats"]["classes"] == 3
    assert data["stats"]["functions"] == 2
    assert data["stats"]["methods"] == 6
    assert data["stats"]["total_items"] == 17
    assert data["stats"]["documented"] == 13
    assert data["stats"]["generated"] == 4
    assert data["stats"]["coverage_pct"] == 76.5
    mods = {m["path"]: m for m in data["modules"]}
    models = mods["ledger/models.py"]
    assert models["generated"] is True
    assert models["summary"].startswith("Module ledger.models (")
    assert "3 class(es): Entry, StorageError, Store" in models["summary"]
    const_names = {c["name"] for c in models["constants"]}
    assert {"VERSION", "ENV_HINT", "FLAG_HINT"} <= const_names
    classes = {c["name"]: c for c in models["classes"]}
    assert classes["Entry"]["fields"][0] == {
        "name": "key", "type": "str", "default": "", "lineno": 15}
    assert classes["StorageError"]["generated"] is False
    assert "derived from Exception" in classes["StorageError"]["summary"] or \
        classes["StorageError"]["doc"] == "Storage failure."
    store = classes["Store"]
    assert store["attributes"] == [{
        "name": "backend", "type": "", "default": "'memory'", "lineno": 26}]
    methods = {m["name"]: m for m in store["methods"]}
    assert methods["__init__"]["parameters"] == [
        {"name": "self", "annotation": "", "default": "", "kind": "positional"},
        {"name": "strict", "annotation": "bool", "default": "True",
         "kind": "keyword-only"},
        {"name": "**extra", "annotation": "", "default": "", "kind": "kwarg"},
    ]
    assert methods["flush"]["async"] is True and methods["flush"]["returns"] == "None"
    assert methods["create"]["decorators"] == ["staticmethod"]
    assert methods["size"]["decorators"] == ["property"]
    assert methods["size"]["signature"] == "def size(self) -> int"
    routes = mods["ledger/api/routes.py"]
    handle = next(f for f in routes["functions"] if f["name"] == "handle")
    assert handle["async"] is True
    assert [p["name"] for p in handle["parameters"]] == [
        "request", "*args", "limit", "**options"]
    parse = next(f for f in routes["functions"] if f["name"] == "parse_limit")
    assert parse["summary"] == "Parse a limit."
    broken = mods["ledger/broken.py"]
    assert "could not be parsed" in broken["summary"]
    assert mods["ledger/api/__init__.py"]["generated"] is True
    assert mods["ledger/api/__init__.py"]["summary"] == (
        "Module ledger.api.__init__ (0 lines) exposes no public definitions.")
    # Search index includes public methods and skips private ones.
    names = {(e["kind"], e["name"]) for e in data["search_index"]}
    assert ("class", "Store") in names and ("method", "Store.put") in names
    assert ("method", "Store.__init__") in names
    assert ("function", "handle") in names


def test_docs_builder_build_outputs_formats_and_refresh(tmp_path):
    ws = make_ledger(tmp_path)
    out = tmp_path / "docs_out"
    assert db.docs_need_refresh(ws, out, "ledger") is True
    summary = db.build_docs(ws, out, package="ledger",
                            title="Ledger Reference", write_source=True)
    assert summary["stats"]["modules"] == 6
    index = db.load_docs_index(out)
    assert index["meta"]["title"] == "Ledger Reference"
    assert index["meta"]["package"] == "ledger"
    assert all(m["source"] for m in index["modules"] if m["lines"] > 0)
    assert db.docs_need_refresh(ws, out, "ledger") is False

    html = (out / "index.html").read_text(encoding="utf-8")
    md = (out / "API_REFERENCE.md").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html and "Ledger Reference" in html
    assert "AUTO-GENERATED" in html and "DOCSTRING" in html
    assert "ledger.models" in html and "Store.put" in html
    assert "Parse problem" in html
    assert "# Ledger Reference" in md
    assert "## `ledger.models`" in md
    assert "### `class Entry`" in md
    assert "class Store" in md and "def put" in md and "Auto-generated" in md
    assert "Grammar" not in md and "Parse error:" in md
    assert "data-module" not in html and "DOC_SEARCH" in html

    out_ns = tmp_path / "docs_no_source"
    db.build_docs(ws, out_ns, package="ledger", title="No Source", write_source=False)
    ns_index = db.load_docs_index(out_ns)
    assert all(m["source"] == "" for m in ns_index["modules"])
    assert "Ledger" in (out_ns / "API_REFERENCE.md").read_text(encoding="utf-8")

    # Touching a source makes the docs stale again; missing index is stale too.
    src = ws / "ledger/models.py"
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert db.docs_need_refresh(ws, out, "ledger") is True
    assert db.docs_need_refresh(ws, tmp_path / "never_built", "ledger") is True
    # A stale/bad index file loads as None, never raises.
    bad_out = tmp_path / "bad_out"
    bad_out.mkdir()
    (bad_out / "docs_index.json").write_text("{not json", encoding="utf-8")
    assert db.load_docs_index(bad_out) is None
    assert db.load_docs_index(tmp_path / "absent_out") is None


def test_docs_builder_cli_and_package_dir_modes(tmp_path, capsys):
    ws = make_orbit(tmp_path)
    pkg_dir = ws / "orbit"
    # Passing the package directory directly works and takes the directory name.
    direct = db.analyze_repo(pkg_dir, "ignored", "Direct Orbit")
    assert direct["meta"]["package"] == "orbit"
    assert sorted(m["path"] for m in direct["modules"]) == [
        "__init__.py", "core/__init__.py", "core/broken.py", "core/empty.py",
        "core/engine.py", "core/legacy.py", "util.py", "vendor/vendored.py",
    ]

    out = tmp_path / "cli_docs"
    rc = db.main(["--repo", str(ws), "--package", "orbit", "--out", str(out),
                  "--title", "Orbit CLI", "--no-source"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "documented 8 modules" in text
    assert "docs site" in text and "markdown" in text and "json index" in text
    idx = db.load_docs_index(out)
    assert idx["meta"]["title"] == "Orbit CLI"
    assert all(m["source"] == "" for m in idx["modules"])
    assert "Orbit CLI" in (out / "index.html").read_text(encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        db.analyze_repo(tmp_path / "missing_repo", "orbit")


def test_docs_builder_multiple_packages_and_empty_package(tmp_path):
    root = tmp_path / "multi"
    _write(root, "pkg_a/__init__.py", '"""A package."""\n')
    _write(root, "pkg_a/alpha.py",
           '"""Alpha module."""\n\n\ndef alpha_fn(x: int) -> int:\n'
           '    """Alpha function."""\n    return x + 1\n')
    _write(root, "pkg_b/__init__.py", '"""B package."""\n')
    _write(root, "pkg_b/sub/__init__.py", '"""Sub package."""\n')
    _write(root, "pkg_b/sub/beta.py",
           '"""Beta module."""\n\n\nclass Beta:\n    """Beta class."""\n\n'
           '    async def go(self) -> str:\n        """Go."""\n        return "beta"\n')
    a = db.analyze_repo(root, "pkg_a", "Package A")
    b = db.analyze_repo(root, "pkg_b", "Package B")
    assert [m["path"] for m in a["modules"]] == ["pkg_a/__init__.py", "pkg_a/alpha.py"]
    assert [m["path"] for m in b["modules"]] == [
        "pkg_b/__init__.py", "pkg_b/sub/__init__.py", "pkg_b/sub/beta.py"]
    assert a["stats"]["classes"] == 0 and a["stats"]["functions"] == 1
    assert b["stats"]["classes"] == 1 and b["stats"]["methods"] == 1
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    db.build_docs(root, out_a, package="pkg_a", title="Docs A")
    db.build_docs(root, out_b, package="pkg_b", title="Docs B")
    html_a = (out_a / "index.html").read_text(encoding="utf-8")
    html_b = (out_b / "index.html").read_text(encoding="utf-8")
    assert "alpha_fn" in html_a and "alpha_fn" not in html_b
    assert "Beta.go" in html_b and "Beta.go" not in html_a
    assert "Docs A" in html_a and "Docs B" in html_b

    empty_root = tmp_path / "empty_repo"
    (empty_root / "emptypkg").mkdir(parents=True)
    empty = db.analyze_repo(empty_root, "emptypkg", "Empty Docs")
    assert empty["stats"]["modules"] == 0 and empty["stats"]["total_items"] == 0
    assert empty["stats"]["coverage_pct"] == 0.0
    out_empty = tmp_path / "empty_docs"
    db.build_docs(empty_root, out_empty, package="emptypkg", title="Empty Docs")
    assert "Empty Docs" in (out_empty / "index.html").read_text(encoding="utf-8")
    assert "- Modules: **0**" in (
        out_empty / "API_REFERENCE.md").read_text(encoding="utf-8")


# ===========================================================================
# oracle.py + design.py across fixture codebases/tasks
# ===========================================================================

def _make_calc_pair(tmp_path: Path):
    base = tmp_path / "calc_base"
    _write(base, "calc/__init__.py", '"""Calc package."""\n')
    _write(base, "calc/ops.py",
           '"""Calc ops."""\n\n\ndef add(a, b):\n    """Add."""\n'
           '    return a + b\n\n\ndef double(x):\n    """Double."""\n'
           '    return x * 2\n')
    ref = tmp_path / "calc_ref"
    shutil.copytree(base, ref)
    _write(ref, "calc/ops.py",
           '"""Calc ops."""\n\n\ndef add(a, b):\n    """Add."""\n'
           '    return a + b\n\n\ndef double(x):\n    """Double."""\n'
           '    return x * 2\n\n\ndef scale(x, factor=1):\n    """Scale."""\n'
           '    return x * factor\n')
    rel = tmp_path / "calc_relations.py"
    rel.write_text(
        'EXPECTED_KIND = {\n'
        '    "relation_add_commutes": "invariant",\n'
        '    "relation_double_value": "invariant",\n'
        '    "relation_scale_exists": "delta",\n'
        '}\n\n'
        'from calc.ops import add, double\n\n\n'
        'def relation_add_commutes():\n'
        '    assert add(1, 2) == add(2, 1)\n\n\n'
        'def relation_double_value():\n'
        '    assert double(3) == 6\n\n\n'
        'def relation_scale_exists():\n'
        '    import calc.ops as ops\n'
        '    assert ops.scale(4, factor=3) == 12\n',
        encoding="utf-8",
    )
    return base, ref, rel


def _make_kvstore_tree(tmp_path: Path, *, bump_stats: bool = False):
    tree = tmp_path / ("kv_bumped" if bump_stats else "kv_base")
    store = (
        '"""KV store fixture."""\n'
        'from dataclasses import dataclass\n\n\n'
        '@dataclass\n'
        'class Item:\n'
        '    key: str\n'
        '    value: int\n\n\n'
        'class Store:\n'
        '    def __init__(self):\n'
        '        self._d = {}\n\n'
        '    def put(self, key, value):\n'
        '        self._d[key] = Item(key, value)\n'
        '        return key\n\n'
        '    def get(self, key):\n'
        '        return self._d.get(key)\n\n'
        '    def stats(self):\n'
        '        return {"count": len(self._d), "keys": sorted(self._d)}\n'
    )
    if bump_stats:
        store = store.replace(
            'return {"count": len(self._d), "keys": sorted(self._d)}',
            'return {"count": len(self._d) + 1, "keys": sorted(self._d)}')
    _write(tree, "kvstore/__init__.py", '"""KV store package."""\n')
    _write(tree, "kvstore/store.py", store)
    return tree


def test_oracle_relations_subprocess_baseline_reference_calc(tmp_path):
    base, ref, rel = _make_calc_pair(tmp_path)
    names = oracle.discover_relations(rel)
    assert names == [
        "relation_add_commutes", "relation_double_value", "relation_scale_exists"]
    assert oracle.expected_kinds(rel) == {
        "relation_add_commutes": "invariant",
        "relation_double_value": "invariant",
        "relation_scale_exists": "delta",
    }
    prepared = oracle.prepare(base, rel, ref, py=sys.executable,
                              allow_error_delta=True)
    assert prepared["file"] == str(rel.resolve())
    assert prepared["baseline"]["relation_add_commutes"]["status"] == "pass"
    assert prepared["baseline"]["relation_scale_exists"]["status"] in ("error", "fail")
    assert prepared["reference"]["relation_scale_exists"]["status"] == "pass"
    gate = prepared["gate"]
    assert gate["ok"] is True
    assert gate["counts"] == {"invariant": 2, "delta": 1, "invalid": 0, "unclassified": 0}
    assert prepared["classification"]["relation_scale_exists"]["kind"] == "delta"
    assert gate["mismatches"] == [] and gate["invalid"] == []

    # Expected-kind mismatch is reported even though classification is clean.
    mis = oracle.classification_gate(
        prepared["baseline"], prepared["reference"],
        expected={"relation_scale_exists": "invariant"},
        allow_error_delta=True)
    assert mis["ok"] is False and mis["mismatches"] == ["relation_scale_exists"]
    assert mis["relations"]["relation_scale_exists"]["mismatch"] is True

    on_ref = oracle.evaluate(ref, prepared, py=sys.executable, allow_unimplemented=False)
    assert on_ref["verdict"]["ok"] is True
    assert sorted(on_ref["verdict"]["passed"]) == sorted(names)
    on_base_pending = oracle.evaluate(base, prepared, py=sys.executable,
                                      allow_unimplemented=True)
    assert on_base_pending["verdict"]["ok"] is True
    assert on_base_pending["verdict"]["pending_deltas"] == ["relation_scale_exists"]
    on_base_strict = oracle.evaluate(base, prepared, py=sys.executable,
                                     allow_unimplemented=False)
    assert on_base_strict["verdict"]["ok"] is False
    assert [f["id"] for f in on_base_strict["verdict"]["delta_failures"]] == [
        "relation_scale_exists"]

    # A relation that raises is status error, still a delta on baseline.
    crash_rel = tmp_path / "crash_rel.py"
    crash_rel.write_text(
        'def relation_crash():\n    raise RuntimeError("boom")\n', encoding="utf-8")
    crash = oracle.run_relations(base, crash_rel, py=sys.executable)
    assert crash["relation_crash"]["status"] == "error"
    assert "RuntimeError: boom" in crash["relation_crash"]["evidence"]


def test_oracle_expected_kinds_gate_and_check_relations_across_tasks():
    # Two different fixture tasks with different relation sets.
    base_a = {"rel_a_inv": {"status": "pass"}, "rel_a_delta": {"status": "fail"}}
    ref_a = {"rel_a_inv": {"status": "pass"}, "rel_a_delta": {"status": "pass"}}
    base_b = {"rel_b_inv": {"status": "pass"}, "rel_b_bad": {"status": "pass"},
              "rel_b_t": {"status": "timeout"}}
    gate_a = oracle.classification_gate(
        base_a, ref_a, expected={"rel_a_inv": "invariant", "rel_a_delta": "delta"})
    assert gate_a["ok"] is True
    assert gate_a["counts"] == {"invariant": 1, "delta": 1, "invalid": 0, "unclassified": 0}
    gate_b = oracle.classification_gate(
        base_b, {"rel_b_bad": {"status": "fail"}},
        expected={"rel_b_inv": "invariant", "rel_b_t": "delta"})
    assert gate_b["ok"] is False
    assert gate_b["invalid"] == ["rel_b_bad", "rel_b_t"]
    assert gate_b["relations"]["rel_b_bad"]["kind"] == "invalid"
    assert "invariant" in gate_b["relations"]["rel_b_bad"]["why"]
    assert gate_b["mismatches"] == ["rel_b_t"]
    assert gate_b["relations"]["rel_b_t"]["kind"] == "unclassified"

    cls = {
        "inv": {"kind": "invariant"},
        "delta_a": {"kind": "delta"},
        "delta_b": {"kind": "delta"},
        "odd": {"kind": "unclassified"},
    }
    running = {"inv": {"status": "pass"}, "delta_a": {"status": "fail"}}
    loose = oracle.check_relations(running, cls, allow_unimplemented=True)
    assert loose["ok"] is False and loose["invalid"] == ["odd"]
    assert loose["pending_deltas"] == ["delta_a", "delta_b"]
    assert loose["passed"] == ["inv"]
    strict = oracle.check_relations(running, cls, allow_unimplemented=False)
    assert strict["ok"] is False
    assert {f["id"] for f in strict["delta_failures"]} == {"delta_a", "delta_b"}
    missing = oracle.check_relations(
        {}, {"inv": {"kind": "invariant"}, "delta_a": {"kind": "delta"}},
        allow_unimplemented=True)
    assert missing["ok"] is False
    assert missing["invariant_failures"][0]["status"] == "crashed"
    assert missing["invariant_failures"][0]["evidence"] == "not run"
    all_pass = oracle.check_relations(
        {"inv": {"status": "pass"}, "delta_a": {"status": "pass"}},
        {"inv": {"kind": "invariant"}, "delta_a": {"kind": "delta"}},
        allow_unimplemented=False)
    assert all_pass == {
        "ok": True, "passed": ["inv", "delta_a"], "invariant_failures": [],
        "pending_deltas": [], "delta_failures": [], "invalid": []}


def test_oracle_tautology_and_real_ls_relation_files():
    expected_counts = {
        "ls1": {"invariant": 2, "delta": 7},
        "ls2": {"invariant": 4, "delta": 5},
        "ls3": {"invariant": 5, "delta": 4},
    }
    for tid, counts in expected_counts.items():
        rel = TASKS / tid / "relations.py"
        names = oracle.discover_relations(rel)
        expected = oracle.expected_kinds(rel)
        assert names and set(names) == set(expected)
        found = {"invariant": 0, "delta": 0}
        for value in expected.values():
            found[value] = found.get(value, 0) + 1
        assert found == counts
        src = rel.read_text(encoding="utf-8")
        assert oracle.tautology_ok(src, unit_names=set(names)) is True
        issues = oracle.tautology_check(src, unit_names=set(names), filename=rel.name)
        assert not [i for i in issues if i["level"] == "error"]

    bad = oracle.tautology_check("def relation_broken(:\n", filename="broken_rel.py")
    assert bad and bad[0]["level"] == "error"
    assert bad[0]["function"] == "broken_rel.py"
    mixed = oracle.tautology_check(
        "async def relation_ok():\n    assert compute(1) == compute(2)\n\n"
        "def relation_same():\n    assert compute(1) == compute(1)\n\n"
        "def relation_warn():\n    assert helper(1) == helper(2)\n",
        unit_names={"compute"})
    assert any(i["level"] == "error" for i in mixed)
    assert any(i["level"] == "warning" and i["function"] == "relation_warn"
               for i in mixed)


def test_oracle_corpus_record_replay_kvstore_modes(tmp_path):
    base = _make_kvstore_tree(tmp_path)
    spec = {
        "boundary": "kvstore.store.Store",
        "mask": ["secret"],
        "steps": [
            {"op": "construct", "module": "kvstore.store", "name": "Store",
             "args": [], "as": "s"},
            {"op": "method", "on": "s", "name": "put", "args": ["a", 1]},
            {"op": "method", "on": "s", "name": "put", "args": ["b", 2]},
            {"op": "method", "on": "s", "name": "get", "args": ["a"],
             "capture": True, "case": "get-hit"},
            {"op": "method", "on": "s", "name": "get", "args": ["z"],
             "capture": True, "case": "get-miss"},
            {"op": "method", "on": "s", "name": "stats",
             "capture": True, "case": "stats"},
        ],
    }
    corpus = oracle.record_corpus(base, spec, py=sys.executable)
    assert corpus["ok"] is True and corpus["version"] == 1
    assert corpus["boundary"] == "kvstore.store.Store"
    cases = {c["case"]: c for c in corpus["cases"]}
    assert cases["get-hit"]["output"] == {"key": "a", "value": 1}
    assert cases["get-miss"]["output"] is None
    assert cases["stats"]["output"] == {"count": 2, "keys": ["a", "b"]}

    replay = oracle.replay_corpus(base, corpus, py=sys.executable)
    assert replay["ok"] is True
    assert replay["regressions"] == [] and replay["deltas"] == []
    assert all(row["status"] == "unchanged" for row in replay["cases"].values())

    bumped = _make_kvstore_tree(tmp_path, bump_stats=True)
    reg = oracle.replay_corpus(bumped, corpus, py=sys.executable)
    assert reg["ok"] is False
    assert reg["regressions"] == ["stats"]
    assert reg["cases"]["stats"]["status"] == "regression"
    assert reg["cases"]["stats"]["recorded"] == {"count": 2, "keys": ["a", "b"]}
    assert reg["cases"]["stats"]["actual"] == {"count": 3, "keys": ["a", "b"]}
    assert reg["cases"]["get-hit"]["status"] == "unchanged"
    allowed = oracle.replay_corpus(
        bumped, corpus, py=sys.executable, allow_delta=["st*"])
    assert allowed["ok"] is True and allowed["deltas"] == ["stats"]
    assert allowed["regressions"] == []


def test_design_validation_orbit_task_and_options(tmp_path):
    ws, task = make_whack_orbit_ws(tmp_path)
    good = {
        "requirements": [
            {"id": "R1", "text": "fetch normalises keys", "source": "spec:0",
             "oracle": "relation"},
            {"id": "R2", "text": "collect limits items", "source": "spec:1",
             "oracle": "metamorphic"},
            {"id": "R3", "text": "docs note the helper", "source": "spec:2",
             "oracle": "contract"},
        ],
        "tests": [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.orbit.engine:Engine.fetch", "oracle": "naive",
             "assertion": "fetch uppercases keys", "covers": []},
            {"id": "W2", "kind": "white-box", "requirement": "R2",
             "target": "whack26.orbit.util:collect", "oracle": "relation",
             "assertion": "collect respects limit", "covers": []},
            {"id": "B1", "kind": "black", "requirement": "R1",
             "target": "whack26.orbit.engine:Engine", "oracle": "contract",
             "assertion": "engine start/fetch contract", "covers": ["test_start_default"]},
            {"id": "B2", "kind": "black-box", "requirement": "R2",
             "target": "whack26.orbit.newmod:Anything", "oracle": "metamorphic",
             "assertion": "new module surface", "covers": ["test_fetch_roundtrip"]},
            {"id": "B3", "kind": "black", "requirement": "R3",
             "target": "whack26.orbit.engine:Engine.run", "oracle": "naive-model",
             "assertion": "docs describe helper",
             "covers": ["test_item_describe", "test_collect_async"]},
        ],
        "phases": [
            {"id": 1, "goal": "schema", "files": ["whack26/orbit/engine.py"],
             "clauses": ["R1"], "tests": ["W1", "B1"], "depends_on": []},
            {"id": 2, "goal": "util", "files": [
                "whack26/orbit/util.py", "whack26/orbit/newmod.py"],
             "clauses": ["R2"], "tests": ["W2", "B2"], "depends_on": [1]},
            {"id": 3, "goal": "docs", "files": ["docs/README.md"],
             "clauses": ["R3"], "tests": ["B3"], "depends_on": [1]},
        ],
        "invariants": ["Engine.fetch normalises keys before returning",
                       "collect respects limit",
                       "Engine.run keeps docs helper behavior"],
        "api_contract": {
            "exports": [
                {"module": "whack26.orbit.engine", "symbol": "Engine",
                 "kind": "class", "signature": "Engine()", "parameters": {},
                 "returns": "Engine instance", "raises": [],
                 "behavior": ["provides fetch and run operations"],
                 "contract_refs": ["R1", "R3"],
                 "testability": "pure in-memory engine"},
                {"module": "whack26.orbit.engine", "symbol": "Engine.fetch",
                 "kind": "method", "signature": "fetch(self, key)",
                 "parameters": {"key": "lookup key to fetch"},
                 "returns": "normalised lookup result", "raises": [],
                 "behavior": ["fetch uppercases keys"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory engine"},
                {"module": "whack26.orbit.util", "symbol": "collect",
                 "kind": "function",
                 "signature": "collect(items, limit=None, *, options=())",
                 "parameters": {"items": "input iterable",
                                "limit": "maximum number of items",
                                "options": "keyword options"},
                 "returns": "collected list", "raises": [],
                 "behavior": ["collect respects limit"],
                 "contract_refs": ["R2"],
                 "testability": "pure in-memory function"},
                {"module": "whack26.orbit.newmod", "symbol": "Anything",
                 "kind": "function", "signature": "Anything()",
                 "parameters": {}, "returns": "value", "raises": [],
                 "behavior": ["new module surface"],
                 "contract_refs": ["R2"],
                 "testability": "pure in-memory function"},
                {"module": "whack26.orbit.engine", "symbol": "Engine.run",
                 "kind": "method", "signature": "run(self)",
                 "parameters": {}, "returns": "run result", "raises": [],
                 "behavior": ["run executes the documented helper"],
                 "contract_refs": ["R3"],
                 "testability": "pure in-memory engine"},
            ],
            "testability": ["pure in-memory objects; no network"],
        },
    }
    # W1 target and B3 target on a required module accept any symbol; the
    # alias spellings are normalised before validation.
    assert design.design_check(good, task, ws) == [{"id": "design_checks", "ok": True}]
    assert design.visible_test_names(ws, task) == {
        "tests/test_engine.py": ["test_start_default", "test_fetch_roundtrip"],
        "tests/test_util.py": ["test_item_describe", "test_collect_async"],
    }
    targets, required = design.collect_symbols(ws, task)
    assert "whack26.orbit.engine" in targets and "Engine.fetch" in targets["whack26.orbit.engine"]
    assert "whack26.orbit.util" in targets and "collect" in targets["whack26.orbit.util"]
    assert required == {"whack26.orbit.engine", "whack26.orbit.newmod"}
    assert "whack26.orbit.engine: Engine, Engine.fetch, Engine.label, Engine.start, helper" in \
        design._api_index(ws, task)
    assert "whack26.orbit.newmod: (new module)" in design._api_index(ws, task)

    # Drop visible test coverage.
    bad = copy.deepcopy(good)
    bad["tests"][-1]["covers"] = ["test_item_describe"]
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    assert ("visible_coverage", "test_collect_async") in {
        (f["id"], f["item"]) for f in fails}

    # Nonexistent phase file that is not a required file.
    bad = copy.deepcopy(good)
    bad["phases"][2]["files"] = ["docs/missing.md"]
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    ids = {(f["id"], f["item"]) for f in fails}
    assert ("phases_files", "3") in ids
    assert ("phases_files", "required_files") in ids

    # Target outside whack26 / unknown symbol on non-required module.
    bad = copy.deepcopy(good)
    bad["tests"][0]["target"] = "orbit.core.engine:Engine.fetch"
    bad["tests"][1]["target"] = "whack26.orbit.util:missing_symbol"
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    ev = {(f["id"], f["item"]): f["evidence"] for f in fails}
    assert "not in whack26" in ev[("tests_target", "W1")]
    assert "not found" in ev[("tests_target", "W2")]

    # Phase dependency cycle and an untested/unphased requirement.
    bad = copy.deepcopy(good)
    bad["requirements"].append({"id": "R9", "text": "extra", "source": "spec:2",
                                "oracle": "contract"})
    bad["phases"][0]["depends_on"] = [3]
    bad["phases"][2]["depends_on"] = [1]
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    items = {(f["id"], f["item"]) for f in fails}
    assert ("requirements_tested", "R9") in items
    assert ("requirements_phased", "R9") in items
    assert ("phases_deps", "1") in items
    assert any(f["id"] == "phases_deps" and "dependency cycle" in f["evidence"]
               for f in fails)


def test_design_validation_ledger_task_aliases_and_failures(tmp_path):
    ws, task = make_whack_ledger_ws(tmp_path)
    good = {
        "requirements": [
            {"id": "R1", "text": "put stores entry", "source": "spec:0",
             "oracle": "relation"},
            {"id": "R2", "text": "routes handle and parse", "source": "spec:1",
             "oracle": "contract"},
        ],
        "tests": [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.ledger.models:Store.put", "oracle": "naive",
             "assertion": "put stores every field", "covers": []},
            {"id": "W2", "kind": "white", "requirement": "R1",
             "target": "whack26.ledger.models:Entry", "oracle": "naive",
             "assertion": "entry has defaults", "covers": []},
            {"id": "B1", "kind": "black", "requirement": "R1",
             "target": "whack26.ledger.models:Store", "oracle": "relation",
             "assertion": "store roundtrip",
             "covers": ["test_store_create", "test_store_put", "test_entry_default"]},
            {"id": "B2", "kind": "black", "requirement": "R2",
             "target": "whack26.ledger.api.routes:handle", "oracle": "contract",
             "assertion": "routes surface", "covers": ["test_handle_async", "test_parse_limit"]},
        ],
        "phases": [
            {"id": 1, "goal": "models", "files": ["whack26/ledger/models.py"],
             "clauses": ["R1"], "tests": ["W1", "W2", "B1"], "depends_on": []},
            {"id": 2, "goal": "routes", "files": ["whack26/ledger/api/routes.py"],
             "clauses": ["R2"], "tests": ["B2"], "depends_on": [1]},
            {"id": 3, "goal": "models polish", "files": ["whack26/ledger/models.py"],
             "clauses": ["R1"], "tests": ["W1", "B1"], "depends_on": [1]},
        ],
        "invariants": ["Store.put records entries without dropping fields",
                       "Store exposes stored entries",
                       "handle returns the incoming request"],
        "api_contract": {
            "exports": [
                {"module": "whack26.ledger.models", "symbol": "Store",
                 "kind": "class", "signature": "Store()", "parameters": {},
                 "returns": "Store instance", "raises": [],
                 "behavior": ["stores and returns ledger entries"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory store"},
                {"module": "whack26.ledger.models", "symbol": "Store.put",
                 "kind": "method",
                 "signature": "put(self, entry, *, flush=True)",
                 "parameters": {"entry": "entry value to store",
                                "flush": "whether to flush immediately"},
                 "returns": "None", "raises": [],
                 "behavior": ["put stores every field of the entry"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory store"},
                {"module": "whack26.ledger.models", "symbol": "Entry",
                 "kind": "class",
                 "signature": "Entry(key, *, amount=0, note='')",
                 "parameters": {"key": "entry key",
                                "amount": "entry amount",
                                "note": "entry note"},
                 "returns": "Entry instance", "raises": [],
                 "behavior": ["entry keeps documented defaults"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory value object"},
                {"module": "whack26.ledger.api.routes", "symbol": "handle",
                 "kind": "function",
                 "signature": "handle(request, *, limit=None)",
                 "parameters": {"request": "incoming request",
                                "limit": "optional limit"},
                 "returns": "the incoming request", "raises": [],
                 "behavior": ["handle returns the incoming request"],
                 "contract_refs": ["R2"],
                 "testability": "pure in-memory function"},
            ],
            "testability": ["pure in-memory objects; no network"],
        },
    }
    assert design.design_check(good, task, ws) == [{"id": "design_checks", "ok": True}]
    assert design.visible_test_names(ws, task) == {
        "tests/test_models.py": ["test_store_create", "test_store_put", "test_entry_default"],
        "tests/test_routes.py": ["test_handle_async", "test_parse_limit"],
    }
    assert "whack26.ledger.models: Entry, StorageError, Store, Store.__init__, " \
        "Store.create, Store.flush, Store.from_entries, Store.put, Store.size" \
        in design._api_index(ws, task)
    assert "whack26.ledger.api.routes: handle, parse_limit" in design._api_index(ws, task)

    # Missing black-box coverage for one visible test.
    bad = copy.deepcopy(good)
    bad["tests"][3]["covers"] = ["test_handle_async"]
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    assert ("visible_coverage", "test_parse_limit") in {
        (f["id"], f["item"]) for f in fails}

    # Bad kind/oracle/target and phase required-file/dependency checks.
    bad = copy.deepcopy(good)
    bad["tests"][0]["kind"] = "grey-box"
    bad["tests"][0]["oracle"] = "intuition"
    bad["tests"][0]["target"] = "whack26.ledger.util:Missing"
    bad["tests"][1]["requirement"] = "R404"
    bad["tests"][1]["assertion"] = "   "
    bad["phases"][2]["files"] = ["whack26/ledger/models.py", "docs/ghost.md"]
    bad["phases"][2]["depends_on"] = [99]
    bad["invariants"] = ["ok", " "]
    fails = [f for f in design.design_check(bad, task, ws) if not f.get("ok", True)]
    ids = {(f["id"], f["item"]) for f in fails}
    assert ("tests_schema", "W1") in ids
    assert ("tests_oracle", "W1") in ids
    assert ("tests_target", "W1") in ids
    assert ("tests_requirement", "W2") in ids
    assert ("tests_schema", "W2") in ids
    assert ("phases_files", "3") in ids
    assert ("phases_deps", "3") in ids
    assert ("plan_invariants", "invariants") in ids
    # Wrong required_files list is flagged against phases.
    bad_task = dict(task, required_files=task["required_files"] + ["whack26/ledger/new.py"])
    fails = [f for f in design.design_check(good, bad_task, ws)
             if not f.get("ok", True)]
    assert ("phases_files", "required_files") in {(f["id"], f["item"]) for f in fails}


# ===========================================================================
# longscope_task.py / longscope_twoagent.py across tasks and codebases
# ===========================================================================

def test_longscope_task_load_real_ls1_ls2_ls3_and_custom_tasks(tmp_path, monkeypatch):
    loaded = {tid: lt.load_task(tid) for tid in ("ls1", "ls2", "ls3")}
    for tid, task in loaded.items():
        assert task["id"] == tid
        assert task["required_files"] and len(task["phases"]) >= 3
        assert task["relations"] == "relations.py"
        assert all(f for p in task["phases"] for f in p["files"])
        assert (TASKS / tid / "relations.py").exists()
        assert (TASKS / tid / "task.json").exists()
    assert set(loaded["ls3"]) >= {"corpus", "phase_tests"}
    assert "corpus" not in loaded["ls1"] and "corpus" not in loaded["ls2"]
    assert "registry.py" in loaded["ls1"]["required_files"][0]
    assert "retry.py" in loaded["ls2"]["required_files"][0]
    assert any(f.endswith("cache.py") for f in loaded["ls3"]["required_files"])

    custom = tmp_path / "tasks"
    _write(custom, "custom-alpha/task.json", json.dumps({
        "id": "custom-alpha", "title": "Résumé Ω alpha",
        "required_files": ["pkg/a.py"], "phases": [{"id": 1, "files": ["pkg/a.py"]}],
        "spec": ["alpha"],
    }, ensure_ascii=False))
    _write(custom, "custom-beta/task.json", json.dumps({
        "id": "custom-beta", "title": "Beta flat",
        "required_files": ["lib/b.py", "docs/spec.md"],
        "phases": [{"id": 1, "files": ["lib/b.py"]},
                   {"id": 2, "files": ["docs/spec.md"], "depends_on": [1]}],
        "spec": ["beta"],
    }))
    _write(custom, "not-a-task/readme.md", "ignored\n")
    monkeypatch.setattr(lt, "TASKS", custom)
    alpha = lt.load_task("custom-alpha")
    beta = lt.load_task("custom-beta")
    assert alpha["title"] == "Résumé Ω alpha"
    assert beta["required_files"] == ["lib/b.py", "docs/spec.md"]
    assert beta["phases"][1]["depends_on"] == [1]
    with pytest.raises(FileNotFoundError):
        lt.load_task("custom-missing")


def test_check_plan_real_ls_tasks_and_alternate_phase_layouts(tmp_path):
    assert REPO.is_dir()
    for tid in ("ls1", "ls2", "ls3"):
        task = lt.load_task(tid)
        plan = {"phases": copy.deepcopy(task["phases"]),
                "invariants": ["existing tests keep passing"]}
        assert lt.check_plan(plan, task, REPO) == [], tid
        req = task["required_files"][0]
        bad = copy.deepcopy(plan)
        for p in bad["phases"]:
            p["files"] = [f for f in p.get("files") or [] if f != req]
        errs = lt.check_plan(bad, task, REPO)
        assert f"plan does not touch required file: {req}" in errs
        bad2 = copy.deepcopy(plan)
        bad2["phases"][0].setdefault("depends_on", []).append(999)
        bad2["invariants"] = []
        errs2 = lt.check_plan(bad2, task, REPO)
        assert "phase 1: unknown dependency 999" in errs2
        assert "plan has no invariants" in errs2

    ws = tmp_path / "alt_ws"
    _write(ws, "lib/core/a.py", "A = 1\n")
    _write(ws, "lib/ui/b.py", "B = 2\n")
    _write(ws, "docs/notes.md", "# Notes\n")
    task = {"required_files": ["lib/core/a.py", "lib/ui/new.py", "docs/notes.md"]}
    alt_plan = {
        "phases": [
            {"id": 30, "goal": "parallel ui", "files": ["lib/ui/b.py", "lib/ui/new.py"]},
            {"id": 10, "goal": "core", "files": ["lib/core/a.py"]},
            {"id": 20, "goal": "docs", "files": ["docs/notes.md"],
             "depends_on": [10, 30]},
        ],
        "invariants": ["lib tests keep passing"],
    }
    assert lt.check_plan(alt_plan, task, ws) == []
    broken = copy.deepcopy(alt_plan)
    broken["phases"][0]["files"].append("lib/ui/missing.py")
    broken["phases"][1]["depends_on"] = [20]
    errs = lt.check_plan(broken, task, ws)
    assert "phase 30: file does not exist: lib/ui/missing.py" in errs
    assert any(e.startswith("dependency cycle:") for e in errs)


def test_auto_targets_and_phase_gate_targets_across_codebases(tmp_path):
    ws = make_research_ws(tmp_path)
    t_alpha = {"visible_test_paths": ["tests/test_alpha.py"],
               "required_files": ["whack26/research/alpha.py"]}
    assert lt.auto_targets(ws, t_alpha) == [
        "tests/test_alpha.py", "tests/test_beta_mixed.py"]
    t_gamma = {"visible_test_paths": [], "required_files": ["whack26/research/gamma.py"]}
    assert lt.auto_targets(ws, t_gamma) == ["tests/"]  # 9 hits > 8 skipped
    t_beta = {"required_files": ["whack26/research/beta.py"]}
    assert lt.auto_targets(ws, t_beta) == [
        "tests/test_beta_mixed.py", "tests/test_import_dot.py"]
    t_missing_vis = {"visible_test_paths": ["tests/test_absent.py"],
                     "required_files": ["whack26/other/mod.py"]}
    assert lt.auto_targets(ws, t_missing_vis) == ["tests/"]
    t_vis_plus_beta = {
        "visible_test_paths": ["tests/test_alpha.py"],
        "required_files": ["whack26/research/beta.py"],
    }
    assert lt.auto_targets(ws, t_vis_plus_beta) == [
        "tests/test_alpha.py", "tests/test_beta_mixed.py", "tests/test_import_dot.py"]

    # Non-whack synthetic codebase: only existing visible tests are selected.
    orbit = make_orbit(tmp_path)
    t_orbit = {"visible_test_paths": ["tests/test_engine.py", "tests/test_none.py"],
               "required_files": ["orbit/core/engine.py"]}
    assert lt.auto_targets(orbit, t_orbit) == ["tests/test_engine.py"]
    assert lt.auto_targets(orbit, {"required_files": ["orbit/core/engine.py"]}) == ["tests/test_engine.py"]

    # Explicit phase_tests override auto_targets across task definitions/options.
    assert lt._phase_gate_targets(ws, {"phase_tests": " tests/test_alpha.py "}) == [
        "tests/test_alpha.py"]
    assert lt._phase_gate_targets(ws, {"phase_tests": [
        " tests/test_alpha.py ", "", "tests/test_beta_mixed.py"]}) == [
        "tests/test_alpha.py", "tests/test_beta_mixed.py"]
    assert lt._phase_gate_targets(ws, {"phase_tests": [" ", ""],
                                       "visible_test_paths": ["tests/test_alpha.py"]}) == [
        "tests/test_alpha.py"]
    assert lt._phase_gate_targets(ws, {"phase_tests": [],
                                       "visible_test_paths": ["tests/test_alpha.py"]}) == [
        "tests/test_alpha.py"]


def test_pack_list_across_task_definitions():
    for tid in ("ls1", "ls2", "ls3"):
        task = lt.load_task(tid)
        assert ta.pack_list(task) == (list(task["required_files"])
                                      + list(task.get("extra_context") or []))
    assert ta.pack_list({}) == []
    assert ta.pack_list({"required_files": ["a.py", "a.py"],
                         "extra_context": ["a.py", "b.py"],
                         "visible_test_paths": ["tests/test_x.py", "b.py"]}) == [
        "a.py", "a.py", "b.py", "tests/test_x.py"]
    assert ta.pack_list({"required_files": ["one.py"],
                         "extra_context": ["docs/guide.md"],
                         "visible_test_paths": ["tests/test_one.py"]}) == [
        "one.py", "docs/guide.md", "tests/test_one.py"]


def test_skeleton_context_selected_files_and_modes_across_two_packages(tmp_path, monkeypatch):
    ws = make_twin_ws(tmp_path)
    task = twin_task()
    phase1, phase2 = task["phases"][0], task["phases"][1]
    assert ta.skeleton_selected_files(ws, task, phase=phase1) == [
        "whack26/alpha/core.py", "docs/guide.md",
        "tests/test_alpha.py", "tests/test_beta.py"]
    assert ta.skeleton_selected_files(ws, task, phase=phase1, phases=[phase2, phase1]) == [
        "whack26/alpha/core.py", "whack26/alpha/extra.py",
        "whack26/beta/util.py", "docs/guide.md",
        "tests/test_alpha.py", "tests/test_beta.py"]
    # Out-of-order ids are sorted; missing/duplicate phase files are filtered.
    phase0 = {"id": 0, "files": [
        "whack26/missing.py", "whack26/alpha/core.py", "whack26/alpha/core.py"]}
    assert ta.skeleton_selected_files(ws, task, phases=[phase2, phase1, phase0]) == [
        "whack26/alpha/core.py", "whack26/alpha/extra.py",
        "whack26/beta/util.py", "docs/guide.md",
        "tests/test_alpha.py", "tests/test_beta.py"]

    planned = {"phases": [{"id": 1}]}
    skel = ta.build_skeleton_common(
        ws, task, phase=phase1, planned=planned, spec="Do twin")
    assert "REPO SKELETON + SYMBOL INDEX" in skel
    assert "FULL SOURCE - SELECTED FILES ONLY" in skel
    for rel in ("whack26/alpha/core.py", "docs/guide.md",
                "tests/test_alpha.py", "tests/test_beta.py"):
        assert f"===== FILE: {rel} =====" in skel
    assert "===== FILE: whack26/beta/util.py =====" not in skel
    assert "===== FILE: whack26/alpha/extra.py =====" not in skel
    # Unselected modules appear only as skeleton signatures, never raw bodies.
    assert "beta-body-only-marker" not in skel
    assert "alpha-extra-body-marker" not in skel
    assert "async def fetch(url: str) -> str" in skel
    assert "class Beta" in skel
    assert '{"phases": [{"id": 1}]}' in skel

    legacy = ta._build_legacy_common(ws, task, "Do twin", planned)
    for marker in ("beta-body-only-marker", "TWIN_DOC_MARKER",
                   "API INDEX", "MODULES IN THE REPOSITORY"):
        assert marker in legacy
    assert "whack26/beta/util.py" in legacy
    assert "whack26/alpha/: __init__.py, core.py, extra.py" in legacy

    monkeypatch.setenv("HARNESS_SKELETON", "1")
    assert ta.build_common_context(ws, task, "Do twin", planned,
                                   phase=phase1) == skel
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    legacy_via_ctx = ta.build_common_context(
        ws, task, "Do twin", planned, phase=phase1)
    assert legacy_via_ctx.startswith(
        "You are working in a Python repository. The context below is the current source.")
    assert "REPO SKELETON + SYMBOL INDEX" not in legacy_via_ctx
    assert "beta-body-only-marker" in legacy_via_ctx
    # Explicit use_skeleton overrides the environment in both directions.
    assert ta.build_common_context(ws, task, "Do twin", planned,
                                   phase=phase1, use_skeleton=True) == skel
    assert "REPO SKELETON + SYMBOL INDEX" not in ta.build_common_context(
        ws, task, "Do twin", planned, phase=phase1, use_skeleton=False)
    monkeypatch.setenv("HARNESS_SKELETON", "auto")
    auto = ta.build_common_context(ws, task, "Do twin", planned, phase=phase1)
    assert auto in (skel, legacy)
    assert len(auto) == min(len(skel), len(legacy))


def test_build_common_context_phase_batches_caps_and_fallback(tmp_path, monkeypatch):
    ws = make_twin_ws(tmp_path)
    task = twin_task()
    phase1, phase2 = task["phases"][0], task["phases"][1]
    batched = ta.build_skeleton_common(
        ws, task, phases=[phase2, phase1], planned='{"phases": []}',
        spec="Do twin", max_skeleton_chars=600)
    assert "skeleton truncated to fit the context budget" in batched
    for rel in ("whack26/alpha/core.py", "whack26/alpha/extra.py",
                "whack26/beta/util.py"):
        assert f"===== FILE: {rel} =====" in batched
    assert "Do twin" in batched

    # Skeleton source cap trims the full-source section but keeps the skeleton.
    monkeypatch.setenv("HARNESS_SKELETON_SOURCE_CAP", "80")
    minimal = ta.build_skeleton_common(ws, task, phase=phase1, spec="Do twin")
    assert "===== FILE: " not in minimal
    assert "REPO SKELETON + SYMBOL INDEX" in minimal
    monkeypatch.setenv("HARNESS_SKELETON_SOURCE_CAP", "not-a-number")
    restored = ta.build_skeleton_common(ws, task, phase=phase1, spec="Do twin")
    assert "===== FILE: whack26/alpha/core.py =====" in restored

    # repo_index_safe and build_skeleton_common survive an empty/missing root.
    empty = tmp_path / "empty_ws"
    empty.mkdir()
    idx = ta.repo_index_safe(empty)
    assert idx["stats"]["modules"] == 0 and idx["fingerprint"]
    empty_task = {"spec": ["Nothing to do."], "required_files": [],
                  "visible_test_paths": [], "extra_context": []}
    empty_skel = ta.build_common_context(empty, empty_task, "Nothing to do.",
                                         {"phases": []}, use_skeleton=True)
    assert "(none)" in empty_skel and "Nothing to do." in empty_skel
    assert "REPO SKELETON + SYMBOL INDEX" in empty_skel
    empty_legacy = ta.build_common_context(empty, empty_task, "Nothing to do.",
                                           {"phases": []}, use_skeleton=False)
    assert "Nothing to do." in empty_legacy
    assert ta.pack_list(empty_task) == []
    assert ta.module_manifest(empty) == ""
    assert ta.api_index(empty, ["missing.py"]) == ""


def test_skeleton_env_flags_and_invalid_caps(tmp_path, monkeypatch):
    for raw, expected in (
        ("1", "force"), ("true", "force"), ("YES", "force"), ("force", "force"),
        ("auto", "auto"), ("2", "auto"), ("0", "off"), ("", "off"),
        ("  ", "off"), ("bogus", "off"),
    ):
        monkeypatch.setenv("HARNESS_SKELETON", raw)
        assert ta.skeleton_mode() == expected, raw
        assert ta.skeleton_enabled() is (expected != "off")
    monkeypatch.delenv("HARNESS_SKELETON", raising=False)
    assert ta.skeleton_mode() == "off" and ta.skeleton_enabled() is False

    ws = make_twin_ws(tmp_path)
    task = twin_task()
    monkeypatch.setenv("HARNESS_SKELETON", "1")
    monkeypatch.setenv("HARNESS_SKELETON_MAX_CHARS", "bad-int")
    out = ta.build_skeleton_common(ws, task, phase=task["phases"][0], spec="Do twin")
    assert "REPO SKELETON + SYMBOL INDEX" in out
    assert "===== FILE: whack26/alpha/core.py =====" in out
    monkeypatch.setenv("HARNESS_SKELETON_MAX_CHARS", "1000")
    capped = ta.build_skeleton_common(ws, task, phase=task["phases"][0], spec="Do twin")
    assert len(capped) > 0


def test_required_symbol_inventory_across_alpha_beta_apis(tmp_path):
    ws = make_twin_ws(tmp_path)
    task = twin_task()
    phase = task["phases"][0]
    inv = ta.required_symbol_inventory(ws, task, phase)
    items = {(e["kind"], e["symbol"]): e for e in inv["items"]}
    expected_keys = {
        ("function", "make_contract"),
        ("method", "Alpha.run"), ("method", "Alpha.convert"),
        ("method", "Alpha.label"), ("method", "ChildAlpha.extra"),
        ("method", "ChildAlpha.inherited_missing"),
        ("method", "Beta.reset"),
        ("kwarg", "Alpha.mode"), ("kwarg", "Beta.strict"),
        ("kwarg", "Beta.schema"),
    }
    assert set(items) == expected_keys
    assert items[("function", "make_contract")]["exists"] is False
    assert items[("function", "make_contract")]["detail"] == "missing function"
    assert items[("method", "Alpha.run")]["exists"] is True
    assert items[("method", "Alpha.run")]["path"] == "whack26/alpha/core.py"
    assert len(items[("method", "Alpha.run")]["evidence"]) >= 2
    assert items[("method", "Alpha.convert")]["exists"] is False
    assert items[("method", "Alpha.convert")]["detail"] == "missing member"
    assert items[("method", "Alpha.label")]["exists"] is True
    assert any("hasattr(Alpha, 'label')" in ev
               for ev in items[("method", "Alpha.label")]["evidence"])
    assert items[("method", "ChildAlpha.extra")]["exists"] is True
    assert items[("method", "ChildAlpha.inherited_missing")]["exists"] is False
    assert items[("method", "Beta.reset")]["path"] == "whack26/beta/util.py"
    assert items[("kwarg", "Alpha.mode")]["exists"] is True
    assert items[("kwarg", "Alpha.mode")]["detail"] == "accepted"
    assert items[("kwarg", "Beta.strict")]["exists"] is True
    assert items[("kwarg", "Beta.schema")]["exists"] is False
    assert items[("kwarg", "Beta.schema")]["detail"] == "not accepted by Beta.__init__"
    assert items[("kwarg", "Beta.schema")]["display"] == "Beta(schema=)"
    missing_syms = {e["symbol"] for e in inv["missing"]}
    assert missing_syms == {
        "make_contract", "Alpha.convert", "ChildAlpha.inherited_missing", "Beta.schema"}
    assert {e["symbol"] for e in inv["kwargs"]} == {"Alpha.mode", "Beta.strict", "Beta.schema"}
    assert inv["index"]["classes"]["Alpha"][0]["path"] == "whack26/alpha/core.py"
    assert ta.extract_required_symbols(ws, task, phase) == inv["items"]

    text = ta.required_symbols_text(ws, task, phase, inventory=inv)
    assert "- Required symbols:" in text
    assert "make_contract (MISSING - create it)" in text
    assert "Alpha.convert (MISSING - create it)" in text
    assert "ChildAlpha.inherited_missing (MISSING - create it)" in text
    assert "Beta(schema=) (MISSING - add constructor kwarg)" in text
    assert "- Existing required symbols:" in text and "Beta(strict=)" in text
    assert "- Existing Alpha members: label, run" in text
    assert "- Existing Beta members: reset" in text


def test_required_symbols_text_phase_contract_and_preflight(tmp_path):
    ws = make_twin_ws(tmp_path)
    task = twin_task()
    rel_file = tmp_path / "twin_relations.py"
    rel_file.write_text(
        "def relation_alpha():\n    pass\n\n"
        "async def relation_beta():\n    pass\n\n"
        "def helper_relation():\n    pass\n", encoding="utf-8")
    contract = ta.phase_contract_text(
        ws, task, {"id": 1, "files": ["whack26/alpha/core.py"]},
        oracle={"file": str(rel_file)})
    assert "- Target files: whack26/alpha/core.py" in contract
    assert "- Visible test files: tests/test_alpha.py, tests/test_beta.py" in contract
    assert "- Test functions:" in contract and "test_alpha_run" in contract
    assert "  - assert a.run() == 1" in contract
    assert "- Oracle relations: relation_alpha, relation_beta" in contract
    assert "helper_relation" not in contract
    assert "Required symbols:" in contract
    assert "make_contract (MISSING - create it)" in contract
    assert "ADD it with" in contract

    # Preflight checks both alpha/beta modules and ignores non-Python paths.
    pre_task = {
        "spec": ["Alpha.missing_method\nBeta constructor takes schema=."],
        "required_files": ["whack26/alpha/core.py", "whack26/beta/util.py"],
    }
    before = ta.ast_contract_preflight(
        ws, pre_task, ph={"files": ["whack26/alpha/core.py"]},
        applied=["whack26/alpha/core.py", "whack26/beta/util.py",
                 "docs/guide.md", "whack26/alpha/core.py"])
    assert before["ok"] is False
    assert before["checked"] == ["whack26/alpha/core.py", "whack26/beta/util.py"]
    errors = "\n".join(before["errors"])
    assert "missing required symbol Alpha.missing_method" in errors
    assert "Beta.__init__ does not accept required constructor kwarg schema=" in errors
    assert {e["symbol"] for e in before["missing_symbols"]} == {"Alpha.missing_method"}
    assert [e["symbol"] for e in before["missing_kwargs"]] == ["Beta.schema"]

    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/alpha/core.py", "class": "Alpha",
         "new_method": "def missing_method(self, value=2):\n"
                       '    """Implement missing_method."""\n'
                       "    return value\n"},
        {"path": "whack26/beta/util.py",
         "find": "def __init__(self, *, strict: bool = True):",
         "replace": "def __init__(self, *, strict: bool = True, schema: str = 'v1'):"},
    ], log=False)
    assert [Path(x).as_posix() for x in applied] == [
        "whack26/alpha/core.py", "whack26/beta/util.py"]
    assert rejected == []
    after = ta.ast_contract_preflight(
        ws, pre_task, applied=["whack26/alpha/core.py", "whack26/beta/util.py"])
    assert after["ok"] is True and after["errors"] == []
    assert after["missing_symbols"] == [] and after["missing_kwargs"] == []

    # Syntax-invalid applied files are reported with the offending line.
    _write(ws, "whack26/alpha/broken.py", "x = 1\ndef broken(:\n")
    broken = ta.ast_contract_preflight(
        ws, {"spec": [], "required_files": []},
        applied=["whack26/alpha/broken.py"])
    assert broken["ok"] is False
    assert "syntax error line 2" in "\n".join(broken["errors"])


def test_apply_edits_python_symbols_lines_diff_create_across_modules(tmp_path):
    ws = make_twin_ws(tmp_path)
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/alpha/core.py", "symbol": "Alpha.run",
         "replace": "def run(self, value: int = 1) -> int:\n"
                    '    """Run alpha with a doubled value."""\n'
                    "    return value * 2\n"},
        {"path": "whack26/beta/util.py", "symbol": "fetch",
         "replace": "async def fetch(url: str) -> str:\n"
                    '    """Fetch a URL."""\n'
                    '    return "FIXED:" + url\n'},
    ], log=False)
    assert [Path(x).as_posix() for x in applied] == [
        "whack26/alpha/core.py", "whack26/beta/util.py"]
    assert rejected == []
    core = (ws / "whack26/alpha/core.py").read_text(encoding="utf-8")
    beta = (ws / "whack26/beta/util.py").read_text(encoding="utf-8")
    assert "return value * 2" in core and '"""Run alpha."""' not in core
    assert 'return "FIXED:" + url' in beta and "async def fetch" in beta

    # Line-range edit on the third module (uses the live line number).
    extra = (ws / "whack26/alpha/extra.py").read_text(encoding="utf-8")
    line_no = next(i for i, ln in enumerate(extra.splitlines(), 1)
                   if ln.startswith("ALPHA_SECRET_MARKER"))
    applied2, rejected2 = ta.apply_edits(ws, [
        {"path": "whack26/alpha/extra.py", "line": line_no,
         "replace": 'ALPHA_SECRET_MARKER = "ALPHA_EDITED_TOKEN"'},
    ], log=False)
    assert [Path(x).as_posix() for x in applied2] == ["whack26/alpha/extra.py"]
    assert rejected2 == []
    assert "ALPHA_EDITED_TOKEN" in (
        ws / "whack26/alpha/extra.py").read_text(encoding="utf-8")

    # Unified diff edit to a Python module and creation of a new nested module.
    diff = (
        "--- a/whack26/alpha/core.py\n"
        "+++ b/whack26/alpha/core.py\n"
        "@@ -29,4 +29,4 @@\n"
        "     def label(self) -> str:\n"
        '         """Alpha label."""\n'
        "-        return self.mode\n"
        "+        return self.mode.upper()\n"
    )
    applied3, rejected3 = ta.apply_edits(ws, [
        {"path": "whack26/alpha/core.py", "diff": diff},
        {"path": "whack26/beta/newmod.py", "find": "",
         "replace": '"""New module."""\n\n\ndef added():\n    return 42\n'},
    ], log=False)
    assert [Path(x).as_posix() for x in applied3] == [
        "whack26/alpha/core.py", "whack26/beta/newmod.py"]
    assert rejected3 == []
    assert "return self.mode.upper()" in (
        ws / "whack26/alpha/core.py").read_text(encoding="utf-8")
    new_src = (ws / "whack26/beta/newmod.py").read_text(encoding="utf-8")
    assert "def added()" in new_src
    for rel in ("whack26/alpha/core.py", "whack26/beta/util.py",
                "whack26/alpha/extra.py", "whack26/beta/newmod.py"):
        compile((ws / rel).read_text(encoding="utf-8"), rel, "exec")


def test_apply_edits_non_python_languages_and_rejections(tmp_path):
    ws = make_twin_ws(tmp_path)
    _write(ws, "whack26/docs/concepts.md", "# Ledger\nLEDGER_DOC_TOKEN\n")
    _write(ws, "whack26/config/settings.json", '{"mode": "strict"}\n')
    docs_file = ws / "whack26/docs/concepts.md"
    doc_before = docs_file.read_text(encoding="utf-8")
    util_file = ws / "whack26/beta/util.py"
    util_before = util_file.read_text(encoding="utf-8")
    tests_file = ws / "tests/test_alpha.py"
    tests_before = tests_file.read_text(encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/docs/concepts.md", "find": "LEDGER_DOC_TOKEN",
         "replace": "UPDATED_LEDGER_DOC"},
        {"path": "whack26/scripts/deploy.sh", "content": "#!/bin/sh\necho deploy\n"},
        {"path": "whack26/config/settings.json", "line_start": 1, "line_end": 1,
         "replace": '{"mode": "lenient"}'},
    ], log=False)
    assert [Path(x).as_posix() for x in applied] == [
        "whack26/docs/concepts.md", "whack26/scripts/deploy.sh",
        "whack26/config/settings.json"]
    assert rejected == []
    assert "UPDATED_LEDGER_DOC" in docs_file.read_text(encoding="utf-8")
    assert (ws / "whack26/scripts/deploy.sh").read_text(
        encoding="utf-8").startswith("#!/bin/sh")
    assert json.loads((ws / "whack26/config/settings.json").read_text(
        encoding="utf-8")) == {"mode": "lenient"}

    applied_bad, rejected_bad = ta.apply_edits(ws, [
        {"path": "tests/test_alpha.py", "find": "assert", "replace": "pass"},
        {"path": "whack26/beta/util.py", "whole_file": True,
         "content": "def broken(:\n"},
        {"path": "whack26/alpha/core.py", "whole_file": True,
         "content": "def helper(x):\n    return x\n\n\n"
                    "def helper(x):\n    return x + 1\n"},
        {"path": "whack26/beta/util.py", "symbol": "Beta.reset",
         "replace": 'def reset(self) -> None:\n'
                    '    """Reset beta.\n\n    :param ghost: not real\n    """\n'
                    "    return None\n"},
        {"path": "../escape.py", "content": "x = 1\n"},
    ], log=False)
    assert applied_bad == []
    why = {}
    for r in rejected_bad:
        why.setdefault(r["path"], []).append(r["why"])
    assert why["tests/test_alpha.py"] == ["evaluator test file is immutable"]
    util_why = why["whack26/beta/util.py"]
    assert any(w.startswith("syntax:") for w in util_why)
    assert any(":param ghost:" in w for w in util_why)
    assert any("duplicate def helper" in w
               for w in why["whack26/alpha/core.py"])
    assert why["../escape.py"] == ["bad path"]
    assert tests_file.read_text(encoding="utf-8") == tests_before
    assert util_file.read_text(encoding="utf-8") == util_before
    assert doc_before != docs_file.read_text(encoding="utf-8")
    assert ta.classify_rejection("syntax: invalid syntax") == "syntax"
    assert ta.classify_rejection("would create a duplicate def x") == "duplicate_def"
    assert ta.classify_rejection(":param ghost: is not an argument") == "doc"


def test_unified_diff_parse_apply_multihunk_and_errors(tmp_path):
    ws = tmp_path / "diff_ws"
    _write(ws, "whack26/pkg/calc.py",
           "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\n"
           "def c():\n    return 3\n")
    _write(ws, "whack26/docs/notes.md", "# Notes\nold line\nkeep line\n")
    _write(ws, "whack26/docs/other.md", "alpha\nbeta\n")
    multi = (
        "--- a/whack26/pkg/calc.py\n"
        "+++ b/whack26/pkg/calc.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def a():\n"
        "-    return 1\n"
        "+    return 10\n"
        " \n"
        "@@ -9,2 +9,2 @@\n"
        " def c():\n"
        "-    return 3\n"
        "+    return 30\n"
    )
    sections = ta.parse_unified_diff(multi)
    assert len(sections) == 1
    assert sections[0]["old_path"] == "whack26/pkg/calc.py"
    assert sections[0]["new_path"] == "whack26/pkg/calc.py"
    assert len(sections[0]["hunks"]) == 2
    assert [h["old_start"] for h in sections[0]["hunks"]] == [1, 9]
    src = (ws / "whack26/pkg/calc.py").read_text(encoding="utf-8")
    new_src, err = ta.apply_unified_diff(src, multi)
    assert err is None and "return 10" in new_src and "return 30" in new_src
    compile(new_src, "calc.py", "exec")
    applied, rejected = ta.apply_edits(
        ws, [{"path": "whack26/pkg/calc.py", "patch": multi}], log=False)
    assert [Path(x).as_posix() for x in applied] == ["whack26/pkg/calc.py"]
    assert rejected == []
    assert "return 30" in (ws / "whack26/pkg/calc.py").read_text(encoding="utf-8")

    md_diff = (
        "--- a/whack26/docs/notes.md\n"
        "+++ b/whack26/docs/notes.md\n"
        "@@ -1,3 +1,3 @@\n"
        " # Notes\n"
        "-old line\n"
        "+new line\n"
        " keep line\n"
    )
    applied_md, rejected_md = ta.apply_edits(ws, [{"diff": md_diff}], log=False)
    assert [Path(x).as_posix() for x in applied_md] == ["whack26/docs/notes.md"]
    assert rejected_md == []
    assert "new line" in (ws / "whack26/docs/notes.md").read_text(encoding="utf-8")

    # Multi-section diff with no explicit path updates both files.
    two_file = (
        "--- a/whack26/docs/notes.md\n"
        "+++ b/whack26/docs/notes.md\n"
        "@@ -1,3 +1,3 @@\n"
        " # Notes\n"
        "-new line\n"
        "+final line\n"
        " keep line\n"
        "--- a/whack26/docs/other.md\n"
        "+++ b/whack26/docs/other.md\n"
        "@@ -1,2 +1,2 @@\n"
        "-alpha\n"
        "+ALPHA\n"
        " beta\n"
    )
    assert len(ta.parse_unified_diff(two_file)) == 2
    applied_two, rejected_two = ta.apply_edits(ws, [{"diff": two_file}], log=False)
    assert [Path(x).as_posix() for x in applied_two] == [
        "whack26/docs/notes.md", "whack26/docs/other.md"]
    assert rejected_two == []
    assert "final line" in (ws / "whack26/docs/notes.md").read_text(encoding="utf-8")
    assert (ws / "whack26/docs/other.md").read_text(encoding="utf-8").startswith("ALPHA")
    # Explicit path + multi-section diff is rejected.
    applied_x, rejected_x = ta.apply_edits(
        ws, [{"path": "whack26/docs/notes.md", "diff": two_file}], log=False)
    assert applied_x == [] and "touches multiple files" in rejected_x[0]["why"]

    assert ta.parse_unified_diff("") == []
    assert ta.apply_unified_diff(src, "") == (None, "unified diff contains no hunks")
    mismatch = (
        "--- a/whack26/pkg/calc.py\n+++ b/whack26/pkg/calc.py\n"
        "@@ -1,3 +1,3 @@\n def a():\n"
    )
    new, err = ta.apply_unified_diff(src, mismatch)
    assert new is None and "line count mismatch" in err
    wrong_ctx = (
        "--- a/whack26/pkg/calc.py\n+++ b/whack26/pkg/calc.py\n"
        "@@ -1,1 +1,1 @@\n-not here\n+replacement\n"
    )
    new, err = ta.apply_unified_diff(src, wrong_ctx)
    assert new is None and "mismatch at line 1" in err
    amb_src = "x = 1\nx = 1\n"
    ambiguous = (
        "--- a/a.py\n+++ b/a.py\n"
        "@@ -5,1 +5,1 @@\n-x = 1\n+x = 2\n"
    )
    new, err = ta.apply_unified_diff(amb_src, ambiguous)
    assert new is None and "ambiguous" in err


def test_outcome_and_attempts_matrix_across_task_results(tmp_path):
    verified = {
        "ok": True,
        "plan_valid": True,
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}},
        "corpus": {"ok": True, "regressions": []},
        "integrity": {"ok": True},
        "elapsed_s": 12.5,
        "two_agent": {
            "design": {"status": "satisfied", "alignment": {"kept": []}},
            "mutation": [{"total": 4, "killed": 4, "survived": [], "uncovered": []}],
        },
    }
    oc = outcome.compute_outcome(verified)
    assert oc["outcome"] == "success_verified"
    assert oc["checks"]["gates_ok"] is True
    assert oc["checks"]["oracle_ok"] is True and oc["checks"]["corpus_ok"] is True
    assert oc["levels"] == {"L1": True, "L2": True, "L4": True, "L5": False}
    vs = outcome.verification_summary(verified)
    assert vs["L1_deterministic"]["visible_tests"] is True
    assert vs["L1_deterministic"]["hidden_tests"] is True
    assert vs["L1_deterministic"]["relations"] is True
    assert vs["L1_deterministic"]["corpus_replay"] is True
    assert vs["L1_deterministic"]["mutation_check"] is True
    assert vs["L2_rule_ast"]["design_validator"] is True

    unverified = {"gates": {"visible": {"exit": 0}},
                  "plan_valid": True, "integrity": {}}
    assert outcome.compute_outcome(unverified)["outcome"] == "success_unverified"
    assert outcome.verification_summary(unverified)["L1_deterministic"]["relations"] is None

    options = [
        ({"gates": {"visible": {"exit": 0}},
          "oracle": {"final": {"ok": False}}}, "failed", "oracle final check failed"),
        ({"gates": {"visible": {"exit": 0}},
          "corpus": {"ok": False}}, "failed", "golden corpus regression"),
        ({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 1}},
          "oracle": {"final": {"ok": True}}}, "failed", "gates failed"),
        ({}, "failed", "no gates were run"),
        ({"gates": {"visible": {"exit": 0}},
          "design_status": "needs_clarification"}, "needs_clarification", None),
        ({"gates": {"visible": {"exit": 0}},
          "two_agent": {"design": {"status": "tradeoff"}}}, "tradeoff", None),
        ({"gates": {"visible": {"exit": 0}},
          "two_agent": {"design": {"status": "failed"}}}, "failed", None),
        ({"gates": {"visible": {"exit": 0}}, "stalled": True}, "stalled", None),
        ({"gates": {"visible": {"exit": 0}}, "exhausted_budget": True},
         "exhausted_budget", None),
        ({"gates": {"visible": {"exit": 0}},
          "integrity": {"ok": False,
                        "tamper_attempts": [{"path": "tests/test_x.py"}]}},
         "unsafe_invalid", None),
        ({"gates": {"visible": {"exit": 0}}, "integrity": {"ok": False}},
         "unsafe_invalid", None),
    ]
    for result, expected_outcome, reason in options:
        got = outcome.compute_outcome(result)
        assert got["outcome"] == expected_outcome, result
        if reason:
            assert reason in " ".join(got["reasons"]), (result, got["reasons"])
    tampered = outcome.compute_outcome(options[-2][0])
    assert "tests/test_x.py" in tampered["reasons"][0]
    assert tampered["levels"]["L1"] is False and tampered["levels"]["L2"] is False
    clar = outcome.verification_summary({"design_status": "needs_clarification"})
    assert clar["L2_rule_ast"]["design_validator"] is None
    assert clar["L5_human"]["clarification_answers"] == 0

    agg = attempts.aggregate_attempts([
        {"outcome": "success_verified", "ok": True, "elapsed_s": "10.5",
         "two_agent": {
             "calls": [{"timings": {"prompt_n": 100, "predicted_n": 20}}],
             "oracle": {"prompt_n": 5, "predicted_n": 5},
         }},
        {"outcome": "success_unverified", "ok": True, "elapsed_s": 4.5,
         "gates": {"visible": {"prompt_n": 7, "predicted_n": 3}}},
        {"outcome": "failed", "ok": False, "elapsed_s": "bad",
         "oracle": {"prompt_n": 10, "predicted_n": 0}},
        {"ok": True},
        "not-a-dict",
    ])
    assert agg["attempts"] == 4
    assert agg["passed"] == 3 and agg["verified_successes"] == 1
    assert agg["pass_at_1"] is True and agg["pass_hat_k"] is False
    assert agg["outcomes"] == {
        "success_verified": 1, "success_unverified": 2, "failed": 1}
    assert agg["elapsed_s"] == [10.5, 4.5]
    assert agg["median_elapsed_s"] == 7.5 and agg["total_elapsed_s"] == 15.0
    assert agg["total_prompt_tokens"] == 122
    assert agg["total_predicted_tokens"] == 28
    assert agg["total_tokens"] == 150
    assert agg["tokens_per_success"] == 50.0
    assert agg["tokens_per_verified_success"] == 150.0
    all_ok = attempts.aggregate_attempts([
        {"outcome": "success_verified", "ok": True, "elapsed_s": 2},
        {"outcome": "success_unverified", "ok": True, "elapsed_s": 4},
    ])
    assert all_ok["pass_hat_k"] is True
    assert all_ok["tokens_per_verified_success"] == 0.0
    assert all_ok["total_tokens"] == 0
    empty = attempts.aggregate_attempts([])
    assert empty["attempts"] == 0 and empty["pass_at_1"] is False
    assert empty["median_elapsed_s"] is None and empty["tokens_per_success"] is None


# ===========================================================================
# gui_config.py option matrix and launch roundtrips
# ===========================================================================

def test_gui_config_coerce_option_matrix_and_env_flags(tmp_path):
    plan_file = tmp_path / "plans" / "p.json"
    cfg = gc.coerce_config({
        "task": "custom-task", "mode": "reference", "planner": "scripted",
        "protocol": "two-agent", "output": "results\\custom run.json",
        "max_phases": "4", "attempts": "3", "parallel": "2",
        "oracle": False, "oracle_strict": "yes", "use_gpuq": False,
        "job_name": "", "timeout_s": "bad", "vram_mb": "512",
        "answers": "answers.json", "plan_file": str(plan_file),
        "planned_changes": "Change alpha", "planned_changes_file": str(tmp_path / "plan.md"),
        "extra_context": "a.py, b.py\nc.py,a.py",
        "HARNESS_SKELETON": "auto", "HARNESS_REPAIR_PREFETCH": "next_phase",
        "HARNESS_FAIL_FAST_PHASE": "1", "HARNESS_SELF_REVIEW": "off",
        "HARNESS_GATE_TIMEOUT_S": "45.7", "HARNESS_TEMPERATURE": "0.25",
        "HARNESS_TOP_K": "bad", "HARNESS_CTK": " ", "HARNESS_CTV": "f16",
        "HARNESS_TOP_P": "0.95", "HARNESS_SEED": "", "HARNESS_KV": "q4_0",
        "HARNESS_PARALLEL_REPAIR": False, "live_wait": False, "unknown": "x",
    })
    assert cfg["task"] == "custom-task" and cfg["mode"] == "reference"
    assert cfg["planner"] == "scripted" and cfg["protocol"] == "two-agent"
    assert cfg["max_phases"] == 4 and cfg["attempts"] == 3 and cfg["parallel"] == 2
    assert cfg["oracle"] is False and cfg["oracle_strict"] is True
    assert cfg["use_gpuq"] is False and cfg["timeout_s"] == 5400
    assert cfg["vram_mb"] == 512 and cfg["job_name"] == ""
    assert cfg["HARNESS_SKELETON"] == "auto"
    assert cfg["HARNESS_REPAIR_PREFETCH"] == "next_phase"
    assert cfg["HARNESS_FAIL_FAST_PHASE"] is True and cfg["HARNESS_SELF_REVIEW"] is False
    assert cfg["HARNESS_GATE_TIMEOUT_S"] == 45 and cfg["HARNESS_TEMPERATURE"] == 0.25
    assert cfg["HARNESS_TOP_K"] == 1 and cfg["HARNESS_PARALLEL_REPAIR"] is False
    assert cfg["HARNESS_KV"] == "q4_0" and "unknown" not in cfg

    env = gc.env_for(cfg)
    assert env["HARNESS_SKELETON"] == "auto"
    assert env["HARNESS_REPAIR_PREFETCH"] == "next_phase"
    assert env["HARNESS_FAIL_FAST_PHASE"] == "1"
    assert env["HARNESS_SELF_REVIEW"] == "0"
    assert env["HARNESS_PARALLEL_REPAIR"] == "0"
    assert env["HARNESS_GATE_TIMEOUT_S"] == "45"
    assert env["HARNESS_TEMPERATURE"] == "0.25"
    assert env["HARNESS_KV"] == "q4_0"
    assert env["HARNESS_CTV"] == "f16" and env["HARNESS_TOP_P"] == "0.95"
    assert "HARNESS_CTK" not in env and "HARNESS_SEED" not in env
    assert not (gc.OPTIONAL_EMPTY_ENVS & (
        set(gc.OPTIONAL_EMPTY_ENVS) - set(gc.FIELDS_BY_KEY) - set(env)))
    assert "HARNESS_ALIGN_WAIT_FILE" not in env and "HARNESS_ALIGN_WAIT_SEC" not in env
    assert "HARNESS_DEADLINE_TS" not in env

    args = gc.args_for(cfg)
    assert args[0] == str(gc.PYTHON_EXE)
    assert args[1] == str(gc.TOOLS / "longscope_task.py")
    assert args[args.index("--task") + 1] == "custom-task"
    assert args[args.index("--mode") + 1] == "reference"
    assert args[args.index("--planner") + 1] == "scripted"
    assert args[args.index("--protocol") + 1] == "two-agent"
    assert args[args.index("--out") + 1].endswith("results\\custom run.json") or \
        args[args.index("--out") + 1].endswith("results/custom run.json")
    assert args[args.index("--max-phases") + 1] == "4"
    assert args[args.index("--attempts") + 1] == "3"
    assert args[args.index("--parallel") + 1] == "2"
    assert "--no-oracle" in args and "--oracle-strict" in args
    assert args[args.index("--answers") + 1].endswith("answers.json")
    assert args[args.index("--plan-file") + 1].endswith(str(plan_file))
    assert args[args.index("--planned-changes") + 1].endswith("plan.md")
    extras = [args[i + 1] for i, a in enumerate(args) if a == "--extra-context"]
    assert extras == ["a.py", "b.py", "c.py"]

    # Environment-derived live-wait paths follow the configured output file.
    live = gc.coerce_config({"output": "runs/task-two.json", "live_wait": True,
                             "live_wait_timeout": 0})
    live_env = gc.env_for(live)
    assert live_env["HARNESS_ALIGN_WAIT_SEC"] == "0"
    assert live_env["HARNESS_ALIGN_WAIT_FILE"].endswith("task-two.live_answers.json")
    assert gc.coerce_config({"HARNESS_SELF_REVIEW": True})["HARNESS_SELF_REVIEW"] is True
    assert gc.coerce_config(None) == gc.default_config()


def test_gui_config_launch_command_env_roundtrip_option_sets(tmp_path):
    direct = gc.coerce_config({
        "task": "ls1", "mode": "reference", "planner": "scripted",
        "protocol": "single", "output": str(tmp_path / "direct.json"),
        "use_gpuq": False, "max_phases": 0, "attempts": 1,
    })
    cmd = gc.launch_command(direct)
    assert cmd == gc.args_for(direct)
    assert "--env" not in cmd and "--max-phases" not in cmd and "--attempts" not in cmd

    answers = tmp_path / "answers.json"
    answers.write_text('{"clarifications": []}', encoding="utf-8")
    plan_text = "Human plan: update TTL\n"
    cfg = gc.coerce_config({
        "task": "ls2", "mode": "agent", "planner": "model", "protocol": "design",
        "output": str(tmp_path / "runs" / "ls2.json"),
        "use_gpuq": True, "gpuq_cmd": "Z:/fake/gpuq.cmd", "job_name": "matrix-job",
        "timeout_s": 1234, "vram_mb": 4096, "max_phases": 5,
        "attempts": 3, "parallel": 2, "answers": str(answers),
        "planned_changes": plan_text,
        "planned_changes_file": str(tmp_path / "planned.md"),
        "extra_context": "whack26/research/base.py,docs/extra.md",
        "HARNESS_TOP_P": "0.9", "UNKNOWN_KEY": "ignored",
        "HARNESS_KV": "f16", "HARNESS_NP": 4, "HARNESS_PARALLEL_REPAIR": False,
        "HARNESS_SKELETON": "1", "HARNESS_CTK": "", "HARNESS_SEED": "  ",
    })
    saved = gc.save_planned_changes(cfg)
    assert saved == tmp_path / "planned.md"
    assert saved.read_text(encoding="utf-8") == plan_text
    launch = gc.launch_command(cfg)
    assert launch[0] == "Z:/fake/gpuq.cmd" and launch[1] == "submit"
    assert launch[launch.index("--name") + 1] == "matrix-job"
    assert launch[launch.index("--timeout") + 1] == "1234"
    assert launch[launch.index("--vram") + 1] == "4096"
    env = gc.env_for(cfg)
    env_pairs = [launch[i + 1] for i, a in enumerate(launch) if a == "--env"]
    assert env_pairs == [f"{k}={v}" for k, v in env.items()]
    parsed = dict(pair.split("=", 1) for pair in env_pairs)
    assert parsed["HARNESS_TOP_P"] == "0.9"
    assert parsed["HARNESS_KV"] == "f16" and parsed["HARNESS_NP"] == "4"
    assert parsed["HARNESS_PARALLEL_REPAIR"] == "0"
    assert parsed["HARNESS_SKELETON"] == "1"
    assert "HARNESS_CTK" not in parsed and "HARNESS_SEED" not in parsed
    assert parsed["HARNESS_ALIGN_WAIT_FILE"].endswith("ls2.live_answers.json")
    sep = launch.index("--")
    assert launch[sep + 1] == gc.args_for(cfg)[0]
    assert launch[sep + 2:] == gc.args_for(cfg)[1:]
    args = gc.args_for(cfg)
    assert args[args.index("--max-phases") + 1] == "5"
    assert args[args.index("--attempts") + 1] == "3"
    assert args[args.index("--parallel") + 1] == "2"
    assert args[args.index("--answers") + 1] == str(answers)
    assert args[args.index("--planned-changes") + 1] == str(saved)
    extras = [args[i + 1] for i, a in enumerate(args) if a == "--extra-context"]
    assert extras == ["whack26/research/base.py", "docs/extra.md"]

    preview = gc.preview_command(cfg)
    assert preview.startswith("cd /d ")
    assert "set HARNESS_TOP_P=0.9" in preview
    assert "set HARNESS_SKELETON=1" in preview
    assert "Z:/fake/gpuq.cmd" in preview and "matrix-job" in preview

    # Optional-empty flags disappear from both env_for and gpuq --env pairs.
    sparse = gc.coerce_config({
        "task": "ls3", "output": str(tmp_path / "sparse.json"),
        "use_gpuq": True, "gpuq_cmd": "Z:/fake/gpuq.cmd", "vram_mb": 0,
        "HARNESS_CTK": "", "HARNESS_CTV": "", "HARNESS_TOP_P": "",
        "HARNESS_SEED": "", "HARNESS_SERVER_ARGS": "",
    })
    sparse_cmd = gc.launch_command(sparse)
    assert "--vram" not in sparse_cmd
    sparse_pairs = [sparse_cmd[i + 1] for i, a in enumerate(sparse_cmd)
                    if a == "--env"]
    assert all(not p.startswith(("HARNESS_CTK=", "HARNESS_CTV=", "HARNESS_TOP_P=",
                                 "HARNESS_SEED=", "HARNESS_SERVER_ARGS="))
               for p in sparse_pairs)


def test_gui_config_task_discovery_repo_files_and_preview(tmp_path, monkeypatch):
    ws = make_twin_ws(tmp_path)
    assert gc.list_repo_files(ws) == [
        "whack26/__init__.py", "whack26/alpha/__init__.py",
        "whack26/alpha/core.py", "whack26/alpha/extra.py",
        "whack26/beta/__init__.py", "whack26/beta/util.py",
    ]
    assert gc.list_repo_files(tmp_path / "missing_repo") == []

    tasks = tmp_path / "tasks_root"
    for name in ("custom-b", "custom-a"):
        _write(tasks, f"{name}/task.json", json.dumps({"id": name}))
    _write(tasks, "noise/readme.txt", "not a task")
    monkeypatch.setattr(gc, "TASKS", tasks)
    assert gc.available_tasks() == ["custom-a", "custom-b"]

    task_dir = tmp_path / "custom_task_dir"
    _write(task_dir, "task.json", json.dumps({
        "id": "custom",
        "title": "Custom preview task",
        "spec": ["Alpha must handle doubles.", "Documentation is updated."],
        "required_files": ["whack26/alpha/core.py", "whack26/beta/util.py",
                           "whack26/missing.py"],
        "phases": [
            {"id": 2, "goal": "second phase", "files": ["whack26/beta/util.py"]},
            {"id": 1, "goal": "first phase", "files": ["whack26/alpha/core.py"]},
        ],
    }))
    _write(task_dir, "visible/test_v.py",
           "def test_visible():\n    assert True\n")
    cfg = gc.coerce_config({
        "task": "custom", "protocol": "design",
        "output": str(tmp_path / "preview_out.json"),
        "extra_context": "docs/guide.md,missing.txt",
        "planned_changes": "Human preview plan",
        "HARNESS_PACK_CAP": 20000,
    })
    design_view = gc.build_input_preview(cfg, view="design", repo=ws, task_dir=task_dir)
    assert design_view["view"] == "design"
    assert "Human preview plan" in design_view["text"]
    assert "SPEC:" in design_view["text"] and "VISIBLE TESTS:" in design_view["text"]
    assert "REQUIRED FILES:" in design_view["text"]
    assert "test_visible" in design_view["text"]
    assert set(design_view["missing"]) == {"whack26/missing.py", "missing.txt"}
    included = {f["path"]: f["kind"] for f in design_view["files"]}
    assert included == {
        "whack26/alpha/core.py": "required",
        "whack26/beta/util.py": "required",
        "docs/guide.md": "extra",
        "tests/test_ls_visible_test_v.py": "visible",
    }
    assert any("Missing files:" in w for w in design_view["warnings"])
    assert design_view["required_files"] == [
        "whack26/alpha/core.py", "whack26/beta/util.py", "whack26/missing.py"]

    exec_view = gc.build_input_preview(cfg, view="executor", repo=ws, task_dir=task_dir)
    assert "API INDEX" in exec_view["text"]
    assert "PHASE 1: first phase" in exec_view["text"]
    assert "MODULES IN THE REPOSITORY" in exec_view["text"]
    assert any(b.get("lang") == "api" for b in exec_view["highlight_blocks"])
    files_view = gc.build_input_preview(cfg, view="files", repo=ws, task_dir=task_dir)
    assert "# TASK SPEC" in files_view["text"]
    assert "===== FILE: whack26/alpha/core.py =====" in files_view["text"]
    assert "Human preview plan" in files_view["text"]

    # Pack-cap truncation and default view fallback are surfaced as warnings.
    tiny = dict(cfg, HARNESS_PACK_CAP=200)
    truncated = gc.build_input_preview(tiny, repo=ws, task_dir=task_dir)
    assert truncated["view"] == "design"
    assert truncated["omitted_for_cap"] is True
    assert any("pack cap" in w for w in truncated["warnings"])


def test_gui_config_paths_answers_and_summary_helpers(tmp_path):
    questions = [
        {"id": "Q1", "text": "First?", "why": "ambiguous", "options": ["a", "b"],
         "default": "a"},
        {"id": "Q2", "question": "Second?"},
    ]
    tpl = gc.answers_template(questions)
    assert tpl["clarifications"][0] == {
        "id": "Q1", "question": "First?", "why": "ambiguous",
        "options": ["a", "b"], "default": "a", "answer": ""}
    assert tpl["clarifications"][1]["question"] == "Second?"
    answers_path = tmp_path / "nested" / "answers.json"
    saved = gc.save_answers(answers_path, {"Q1": "b", "Q3": "ignored"}, questions)
    assert saved == answers_path
    saved_data = json.loads(saved.read_text(encoding="utf-8"))
    assert [c["answer"] for c in saved_data["clarifications"]] == ["b", ""]

    # summarize_run_result across success/design result files and bad inputs.
    out = tmp_path / "run_result.json"
    out.write_text(json.dumps({
        "task": "ledger-synthetic", "mode": "agent", "ok": True,
        "elapsed_s": 3.5,
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}},
        "corpus": {"ok": True, "regressions": []},
        "integrity": {"ok": True},
        "two_agent": {
            "protocol": "design",
            "design": {"status": "satisfied", "rounds": 1,
                       "design": {"requirements": [1, 2], "tests": [1, 2, 3],
                                  "phases": [1, 2, 3]}},
            "calls": [{"stage": "phase-1-repair", "applied": ["a.py"],
                       "rejected": [{"path": "b.py"}]},
                      {"stage": "plan", "applied": [], "rejected": []}],
            "phases": [{"phase": 1, "gate": {"exit": 0},
                        "oracle": {"ok": True}, "applied": ["a.py"],
                        "rejected": []}],
            "agent_tests": [{"written": True, "discarded": False, "vacuous": False}],
            "mutation": [{"total": 5, "killed": 5,
                          "survived": [], "uncovered": ["u1", "u2"]}],
        },
    }), encoding="utf-8")
    summary = gc.summarize_run_result(out)
    assert summary["task"] == "ledger-synthetic" and summary["outcome"] == "success_verified"
    assert summary["visible_exit"] == 0 and summary["hidden_exit"] == 0
    assert summary["oracle_ok"] is True and summary["corpus_ok"] is True
    assert summary["design_status"] == "satisfied"
    assert summary["design_requirements"] == 2 and summary["design_tests"] == 3
    assert summary["design_phases"] == 3
    assert summary["repair_calls"] == 1 and summary["repair_applied"] == 1
    assert summary["repair_rejected"] == 1
    assert summary["mutation"] == {"total": 5, "killed": 5,
                                   "survived": 0, "uncovered": 2}
    assert summary["agent_tests_kept"] == 1
    assert gc.summarize_run_result(tmp_path / "missing.json") is None
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{nope", encoding="utf-8")
    assert gc.summarize_run_result(bad_json) is None

    # Workspace change discovery and diffs for a different multi-package repo.
    baseline = make_twin_ws(tmp_path / "baseline_root")
    edited = tmp_path / "edited"
    shutil.copytree(baseline, edited)
    core = edited / "whack26/alpha/core.py"
    core.write_text(core.read_text(encoding="utf-8").replace(
        "return value", "return value + 10"), encoding="utf-8")
    _write(edited, "whack26/beta/extra.py", '"""New module."""\nVALUE = 2\n')
    (edited / "whack26/alpha/extra.py").unlink()
    task_dir = tmp_path / "diff_task"
    _write(task_dir, "visible/test_v.py", "def test_visible():\n    assert True\n")
    _write(edited, "tests/test_ls_visible_test_v.py",
           "def test_visible():\n    assert 1 == 2\n")
    changed = gc.discover_changed_files(edited, task_dir, baseline)
    statuses = {c["path"]: c["status"] for c in changed}
    assert statuses["whack26/alpha/core.py"] == "M"
    assert statuses["whack26/beta/extra.py"] == "A"
    assert statuses["whack26/alpha/extra.py"] == "D"
    assert statuses["tests/test_ls_visible_test_v.py"] == "M"
    assert all("tests/test_ls_hidden" not in p for p in statuses)
    diff = gc.compute_diff(edited, task_dir, "whack26/alpha/core.py", baseline)
    assert "-        return value" in diff["diff"]
    assert "+        return value + 10" in diff["diff"]
    assert diff["added"] >= 1 and diff["removed"] >= 1
    added_diff = gc.compute_diff(edited, task_dir, "whack26/beta/extra.py", baseline)
    assert added_diff["baseline"] is None and "VALUE = 2" in added_diff["current"]
    assert "+VALUE = 2" in added_diff["diff"]
    assert gc.discover_changed_files(None, task_dir, baseline) == []


# ===========================================================================
# Cross-tool edge cases
# ===========================================================================

def test_empty_codebases_across_repo_index_docs_and_context(tmp_path):
    empty = tmp_path / "empty_ws"
    empty.mkdir()
    res = ri.generate_index(empty, tmp_path / "empty_index")
    assert res["stats"] == {
        "files": 0, "modules": 0, "tests": 0, "symbols": 0,
        "duplicate_defs": 0, "env_refs": 0, "flag_refs": 0,
    }
    assert res["modules"] == [] and res["tests"] == []
    assert res["fingerprint"] == ri.workspace_hash(empty)
    assert "Files: 0 modules, 0 tests" in res["skeleton_md"]
    assert ri.find_symbol(res, "anything") == []
    assert ri.grep_matches(empty, "anything")["matches"] == []
    assert ri.grep_repo(empty, "anything") == ""
    missing = tmp_path / "not_there"
    assert ri.generate_index(missing)["fingerprint"] == res["fingerprint"]

    empty_repo = tmp_path / "empty_repo"
    (empty_repo / "emptypkg").mkdir(parents=True)
    empty_docs = db.analyze_repo(empty_repo, "emptypkg", "Empty")
    assert empty_docs["modules"] == []
    assert empty_docs["stats"]["coverage_pct"] == 0.0
    with pytest.raises(FileNotFoundError):
        db.analyze_repo(tmp_path / "missing_repo", "emptypkg")

    task = {"spec": ["Empty task."], "required_files": [],
            "visible_test_paths": [], "extra_context": []}
    skel = ta.build_common_context(empty, task, "Empty task.", {"phases": []},
                                   use_skeleton=True)
    legacy = ta.build_common_context(empty, task, "Empty task.", {"phases": []},
                                     use_skeleton=False)
    assert "Empty task." in skel and "(none)" in skel
    assert "Empty task." in legacy
    assert ta.skeleton_selected_files(
        empty, task, phase={"id": 1, "files": ["whack26/nope.py"]}) == []
    assert ta.module_manifest(empty) == ""
    assert ta.read_files(empty, ["whack26/nope.py"]) == ""
    assert ta.live_files(empty, ["whack26/nope.py"]) == ""
    assert ta.current_files(empty, "whack26/nope.py:3") == ""


def test_syntax_errors_missing_files_and_edit_rejection_edge_cases(tmp_path):
    orbit = make_orbit(tmp_path)
    idx = ri.generate_index(orbit)
    by_path = {m["path"]: m for m in idx["modules"]}
    assert by_path["orbit/core/broken.py"]["error"].startswith("SyntaxError:")
    assert by_path["orbit/core/broken.py"]["symbols"] == []
    assert by_path["orbit/core/empty.py"]["line_range"] is None
    assert "## orbit/core/broken.py" in idx["skeleton_md"]
    assert "ERROR: SyntaxError" in idx["skeleton_md"]
    assert ri.read_range(orbit, "orbit/core/empty.py", 1, 5)["text"] == ""
    with pytest.raises(FileNotFoundError):
        ri.read_range(orbit, "orbit/core/missing.py", 1, 5)
    assert "READ RANGE ERROR" in ri.format_range(
        orbit, "orbit/core/missing.py", 1, 5)
    # Syntax errors in tests are indexed with an error, never crash the index.
    assert all("error" not in t for t in idx["tests"])
    _write(orbit, "tests/test_broken.py", "def test_broken(:\n")
    idx2 = ri.generate_index(orbit)
    broken_test = next(t for t in idx2["tests"] if t["path"] == "tests/test_broken.py")
    assert broken_test["error"].startswith("SyntaxError:")
    assert "tests/test_broken.py" in idx2["skeleton_md"]
    assert "ERROR: SyntaxError" in next(
        ln for ln in idx2["skeleton_md"].splitlines()
        if ln.startswith("- tests/test_broken.py"))

    data = db.analyze_repo(orbit, "orbit", "Orbit")
    broken_mod = next(m for m in data["modules"] if m["path"] == "orbit/core/broken.py")
    assert broken_mod["parse_error"].startswith("SyntaxError:")
    assert "could not be parsed" in broken_mod["summary"]
    assert "Parse problem" in db.render_qt_module_html(broken_mod, "dark")
    out = tmp_path / "docs_orbit"
    db.build_docs(orbit, out, package="orbit", title="Orbit")
    assert "Parse error:" in (out / "API_REFERENCE.md").read_text(encoding="utf-8")

    ws = make_twin_ws(tmp_path)
    _write(ws, "whack26/alpha/broken.py", "def bad(:\n")
    api = ta.api_index(ws, [
        "whack26/alpha/core.py", "whack26/alpha/broken.py",
        "whack26/missing.py", "docs/guide.md",
    ])
    assert "whack26/alpha/core.py" in api and "class Alpha" in api
    assert "broken.py" not in api and "missing.py" not in api
    assert ta.grep_repo(ws, "Alpha", max_hits=1).count("\n") == 0
    reads = ta.read_files(ws, [
        "whack26/missing.py", "docs/guide.md", "whack26/alpha/core.py",
        "whack26/alpha/core.py"])
    assert "===== FILE whack26/alpha/core.py =====" in reads
    assert "whack26/missing.py" not in reads and "docs/guide.md" not in reads
    assert reads.count("===== FILE whack26/alpha/core.py =====") == 1
    live = ta.live_files(ws, [
        "whack26/missing.py", "../escape.py", "tests/test_alpha.py",
        "tests/test_agent_phase1.py", "whack26/alpha/core.py"])
    assert "===== CURRENT whack26/alpha/core.py" in live
    assert "whack26/missing.py" not in live and "../escape.py" not in live
    assert "tests/test_alpha.py" not in live
    assert "tests/test_agent_phase1.py" not in live
    current = ta.current_files(ws, "whack26/alpha/core.py:5 tests/test_alpha.py:2")
    assert "===== CURRENT whack26/alpha/core.py" in current
    assert "tests/test_alpha.py" not in current
    assert ta.current_files(ws, "whack26/missing.py:1") == ""

    before = (ws / "whack26/alpha/broken.py").read_text(encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/alpha/broken.py", "symbol": "bad",
         "replace": "def bad():\n    return 1\n"},
    ], log=False)
    assert applied == [] and rejected
    assert "syntax in current file" in rejected[0]["why"]
    assert (ws / "whack26/alpha/broken.py").read_text(encoding="utf-8") == before
    assert ta.classify_rejection(rejected[0]["why"]) == "syntax"


def test_multiple_packages_and_non_python_files_across_tools(tmp_path):
    root = tmp_path / "multi_codebase"
    _write(root, "pkg_a/__init__.py", '"""Package A."""\n')
    _write(root, "pkg_a/mod.py",
           '"""Module A."""\n\n\ndef a_fn(x: int) -> int:\n'
           '    """A function."""\n    return x + 1\n')
    _write(root, "pkg_b/__init__.py", '"""Package B."""\n')
    _write(root, "pkg_b/sub/__init__.py", '"""Sub package."""\n')
    _write(root, "pkg_b/sub/deep.py",
           '"""Deep module."""\n\n\nclass Deep:\n    """Deep class."""\n\n'
           '    async def run(self) -> str:\n        """Run deep."""\n'
           '        return "deep"\n')
    _write(root, "tests/test_a.py",
           "from pkg_a.mod import a_fn\n\n\ndef test_a():\n    assert a_fn(1) == 2\n")
    _write(root, "docs/guide.md", "# Guide\nMULTI_DOC_TOKEN\n")
    _write(root, "scripts/tool.sh", "#!/bin/sh\necho MULTI_DOC_TOKEN\n")
    _write(root, "config/data.json", '{"token": "MULTI_DOC_TOKEN"}\n')

    idx = ri.generate_index(root)
    assert [m["path"] for m in idx["modules"]] == [
        "pkg_a/__init__.py", "pkg_a/mod.py", "pkg_b/__init__.py",
        "pkg_b/sub/__init__.py", "pkg_b/sub/deep.py"]
    assert [t["path"] for t in idx["tests"]] == ["tests/test_a.py"]
    assert ri.find_symbol(idx, "Deep.run", exact=True)[0]["kind"] == "async_method"
    assert ri.find_symbol(idx, "Deep.run", exact=True)[0]["path"] == "pkg_b/sub/deep.py"
    assert idx["modules"][1]["related_tests"] == ["tests/test_a.py"]
    assert ri.grep_matches(root, "MULTI_DOC_TOKEN")["matches"] == []
    assert ri.grep_repo(root, "MULTI_DOC_TOKEN") == ""
    h = ri.workspace_hash(root)
    _write(root, "docs/guide.md", "# Guide changed only\n")
    _write(root, "config/data.json", '{"token": "CHANGED"}\n')
    assert ri.workspace_hash(root) == h

    docs_a = db.analyze_repo(root, "pkg_a", "A")
    docs_b = db.analyze_repo(root, "pkg_b", "B")
    assert [m["path"] for m in docs_a["modules"]] == [
        "pkg_a/__init__.py", "pkg_a/mod.py"]
    assert [m["path"] for m in docs_b["modules"]] == [
        "pkg_b/__init__.py", "pkg_b/sub/__init__.py", "pkg_b/sub/deep.py"]
    assert docs_b["stats"]["classes"] == 1 and docs_b["stats"]["methods"] == 1
    md_b = db.render_api_markdown(docs_b)
    md_a = db.render_api_markdown(docs_a)
    assert "class Deep" in md_b and "async def run" in md_b
    assert "def a_fn" in md_a and "def a_fn" not in md_b
    assert "class Deep" not in md_a
    out_a = tmp_path / "docs_a"
    db.build_docs(root, out_a, package="pkg_a", title="Docs A")
    assert db.docs_need_refresh(root, out_a, "pkg_a") is False
    # Touching pkg_b must not mark pkg_a docs stale.
    deep = root / "pkg_b/sub/deep.py"
    st = deep.stat()
    os.utime(deep, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert db.docs_need_refresh(root, out_a, "pkg_a") is False
    assert db.docs_need_refresh(root, tmp_path / "never", "pkg_b") is True


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
