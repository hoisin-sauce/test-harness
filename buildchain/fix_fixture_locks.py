from pathlib import Path

base = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3")

vis = base / "visible" / "test_ls3_api.py"
s = vis.read_text(encoding="utf-8")
# close the cache in a finally so a failed assertion is not masked by the
# Windows TemporaryDirectory cleanup (PermissionError on a locked sqlite file)
s = s.replace('''    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
        assert a.get(key) is not None
        b = c.ResearchCache(Path(d) / "a.db", schema="v2")
        assert b.get(key) is None, "schema namespacing must live inside get/put"
        b.close(); a.close()''',
'''    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        b = None
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
            assert a.get(key) is not None
            b = c.ResearchCache(Path(d) / "a.db", schema="v2")
            assert b.get(key) is None, "schema namespacing must live inside get/put"
        finally:
            if b is not None:
                b.close()
            a.close()''')

s = s.replace('''    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
        a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
        a.invalidate("arxiv")
        assert a.get(ka) is None, "rows whose source matches the prefix must be removed"
        assert a.get(kz) is not None
        a.close()''',
'''    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
            a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
            a.invalidate("arxiv")
            assert a.get(ka) is None, "rows whose source matches the prefix must be removed"
            assert a.get(kz) is not None
        finally:
            a.close()''')
vis.write_text(s, encoding="utf-8")

hid = base / "hidden" / "test_ls3_invariants.py"
h = hid.read_text(encoding="utf-8")
h = h.replace('''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
        assert a.get(key) is not None
        a.close()
        b = c.ResearchCache(Path(d) / "a.db", schema="v2")
        assert b.get(key) is None
        b.close()''',
'''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        b = None
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
            assert a.get(key) is not None
            a.close()
            b = c.ResearchCache(Path(d) / "a.db", schema="v2")
            assert b.get(key) is None
        finally:
            if b is not None:
                b.close()
            else:
                a.close()''')
h = h.replace('''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=0)
        assert a.get(key) is None
        a.close()''',
'''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=0)
            assert a.get(key) is None
        finally:
            a.close()''')
h = h.replace('''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
        a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
        a.invalidate("arxiv")
        assert a.get(ka) is None
        assert a.get(kz) is not None
        a.close()''',
'''        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
            a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
            a.invalidate("arxiv")
            assert a.get(ka) is None
            assert a.get(kz) is not None
        finally:
            a.close()''')
hid.write_text(h, encoding="utf-8")
print("fixtures close caches in finally (no masked assertions)")
