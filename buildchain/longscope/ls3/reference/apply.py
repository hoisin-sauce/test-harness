"""Reference implementation for LS3 (applied inside a workspace copy)."""
from __future__ import annotations

from pathlib import Path

P = Path(".") / "whack26" / "research" / "cache.py"
s = P.read_text(encoding="utf-8")

# 1. schema kwarg
if "schema: str" not in s:
    s = s.replace(
        "        now: Callable[[], datetime] = _utc_now,\n    ) -> None:",
        "        now: Callable[[], datetime] = _utc_now,\n        schema: str = \"\",\n    ) -> None:",
        1,
    )
    s = s.replace("        self._now = now\n", "        self._now = now\n        self.schema = schema\n", 1)

# 2. namespace on get/put
if "self._ns(key)" not in s:
    s = s.replace(
        "    def get(self, key: str) -> CachedResponse | None:\n",
        "    def get(self, key: str) -> CachedResponse | None:\n        key = self._ns(key)\n",
        1,
    )
    s = s.replace(
        "        fetched_at: str | None = None,\n    ) -> None:\n",
        "        fetched_at: str | None = None,\n    ) -> None:\n        key = self._ns(key)\n",
        1,
    )

# 3. _ns + invalidate next to close()
if "_ns(self" not in s:
    s = s.replace(
        "    def close(self) -> None:\n        self._connection.close()\n",
        "    def close(self) -> None:\n        self._connection.close()\n\n"
        "    def _ns(self, key: str) -> str:\n"
        "        return f\"{self.schema}:{key}\" if self.schema else key\n\n"
        "    def invalidate(self, prefix: str | None = None) -> int:\n"
        "        if prefix is None:\n"
        "            cur = self._connection.execute(\"DELETE FROM api_cache\")\n"
        "        else:\n"
        "            cur = self._connection.execute(\n"
        "                \"DELETE FROM api_cache WHERE source LIKE ? OR cache_key LIKE ?\",\n"
        "                (prefix + \"%\", self._ns(prefix) + \"%\")\n"
        "            )\n"
        "        self._connection.commit()\n"
        "        return int(cur.rowcount or 0)\n",
        1,
    )

P.write_text(s, encoding="utf-8")
print("LS3 reference applied")
