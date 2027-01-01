from pathlib import Path

base = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3")

(base / "hidden" / "test_ls3_invariants.py").write_text('''"""Hidden tests for LS3: schema bump, TTL and prefix invalidation."""
from __future__ import annotations

import importlib
import tempfile
from pathlib import Path


def _mod():
    return importlib.import_module("whack26.research.cache")


def test_schema_bump_misses_old_entries():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        key = c.cache_key("ds", "arxiv", "q")
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
        assert a.get(key) is not None
        a.close()
        b = c.ResearchCache(Path(d) / "a.db", schema="v2")
        assert b.get(key) is None
        b.close()


def test_ttl_expiry():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        key = c.cache_key("ds", "arxiv", "q")
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=0)
        assert a.get(key) is None
        a.close()


def test_prefix_invalidation_scope():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
        a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
        a.invalidate("arxiv")
        assert a.get(ka) is None
        assert a.get(kz) is not None
        a.close()
''', encoding="utf-8")

apply_py = '''"""Reference implementation for LS3 (applied inside a workspace copy)."""
from __future__ import annotations

from pathlib import Path

P = Path(".") / "whack26" / "research" / "cache.py"
s = P.read_text(encoding="utf-8")

# 1. schema kwarg
if "schema: str" not in s:
    s = s.replace(
        "        now: Callable[[], datetime] = _utc_now,\\n    ) -> None:",
        "        now: Callable[[], datetime] = _utc_now,\\n        schema: str = \\"\\",\\n    ) -> None:",
        1,
    )
    s = s.replace("        self._now = now\\n", "        self._now = now\\n        self.schema = schema\\n", 1)

# 2. namespace on get/put
if "self._ns(key)" not in s:
    s = s.replace(
        "    def get(self, key: str) -> CachedResponse | None:\\n",
        "    def get(self, key: str) -> CachedResponse | None:\\n        key = self._ns(key)\\n",
        1,
    )
    s = s.replace(
        "        fetched_at: str | None = None,\\n    ) -> None:\\n",
        "        fetched_at: str | None = None,\\n    ) -> None:\\n        key = self._ns(key)\\n",
        1,
    )

# 3. _ns + invalidate next to close()
if "_ns(self" not in s:
    s = s.replace(
        "    def close(self) -> None:\\n        self._connection.close()\\n",
        "    def close(self) -> None:\\n        self._connection.close()\\n\\n"
        "    def _ns(self, key: str) -> str:\\n"
        "        return f\\"{self.schema}:{key}\\" if self.schema else key\\n\\n"
        "    def invalidate(self, prefix: str | None = None) -> int:\\n"
        "        if prefix is None:\\n"
        "            cur = self._connection.execute(\\"DELETE FROM api_cache\\")\\n"
        "        else:\\n"
        "            cur = self._connection.execute(\\n"
        "                \\"DELETE FROM api_cache WHERE cache_key LIKE ?\\", (self._ns(prefix) + \\"%\\",)\\n"
        "            )\\n"
        "        self._connection.commit()\\n"
        "        return int(cur.rowcount or 0)\\n",
        1,
    )

P.write_text(s, encoding="utf-8")
print("LS3 reference applied")
'''

(base / "reference").mkdir(parents=True, exist_ok=True)
(base / "reference" / "apply.py").write_text(apply_py, encoding="utf-8")
print("LS3 hidden tests rewritten to the real key-based API")
