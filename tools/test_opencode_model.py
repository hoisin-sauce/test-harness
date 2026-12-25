"""Tests for the OpenCode local-model launcher/provider installer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import opencode_model as om  # noqa: E402


def test_merge_preserves_existing_config_and_adds_provider():
    original = {
        "$schema": "https://opencode.ai/config.json",
        "experimental": {"subagent_depth": 3},
        "model": "existing/model",
        "providers": {"existing": {"name": "Existing"}},
    }
    merged = om.merge_provider_config(original, port=8097, alias="qwen4-35b-a3b")
    assert merged["experimental"] == {"subagent_depth": 3}
    assert merged["model"] == "existing/model"  # not changed unless --set-default
    assert merged["providers"]["existing"] == {"name": "Existing"}
    provider = merged["providers"]["local-qwen"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:8097/v1"
    assert provider["body"] == {"temperature": 0.0, "top_k": 1}
    model = provider["models"]["qwen4-35b-a3b"]
    assert model["modelID"] == "qwen4-35b-a3b"
    assert model["capabilities"]["tools"] is True
    assert model["limit"]["context"] == 32768
    assert model["limit"]["input"] == 24576
    assert model["limit"]["output"] == 8192
    assert merged["compaction"]["buffer"] == 3000
    assert merged["compaction"]["keep"]["tokens"] == 6000
    assert merged["compaction"]["background"] is False
    assert model["compatibility"] == {
        "reasoningField": "reasoning_content",
        "maxTokensField": "max_tokens",
        "streamUsage": True,
    }


def test_merge_set_default():
    merged = om.merge_provider_config({}, set_default=True)
    assert merged["model"] == "local-qwen/qwen4-35b-a3b"
    assert merged["$schema"] == "https://opencode.ai/config.json"


def test_merge_migrates_old_compaction_defaults_but_keeps_custom():
    old = {"compaction": {"buffer": 4000, "keep": {"tokens": 8000}, "background": False}}
    merged = om.merge_provider_config(old)
    assert merged["compaction"]["buffer"] == 3000
    assert merged["compaction"]["keep"]["tokens"] == 6000
    custom = {"compaction": {"buffer": 1234, "keep": {"tokens": 2345},
                             "background": False}}
    merged = om.merge_provider_config(custom)
    assert merged["compaction"]["buffer"] == 1234
    assert merged["compaction"]["keep"]["tokens"] == 2345


def test_server_cmd_has_speed_flags():
    assert om.DEFAULT_CTX == 262144
    assert om.DEFAULT_NP == 8
    assert om.DEFAULT_SLOT_CTX == 32768
    cmd = om.build_server_cmd()
    line = " ".join(cmd)
    assert cmd[0].endswith("llama-server.exe")
    for flag in (
        "-c 262144", "-fa on", "-ctk q8_0", "-ctv q8_0", "-ub 256", "-b 8192",
        "-np 8", "--cache-ram 0", "--jinja", "--ple", "--slot-save-path",
        "--spec-type draft-mtp", "--spec-draft-n-max 8", "--alias qwen4-35b-a3b",
    ):
        assert flag in line
    assert "--port 8097" in line
    assert "--host 127.0.0.1" in line
    assert om.DEFAULT_DRAFT_N == 8
    assert om.DEFAULT_NORMAL_DEPTH == 2
    assert om.DEFAULT_READ_DEPTH == 3
    assert om.DEFAULT_TOOL_DEPTH == 4
    custom = " ".join(om.build_server_cmd(port=8123, ctx=163840, np=5, draft_n=4))
    assert "-c 163840" in custom and "-np 5" in custom and "--port 8123" in custom
    no_mtp = " ".join(om.build_server_cmd(mtp=False))
    assert "--spec-type" not in no_mtp and "--spec-draft-n-max" not in no_mtp


def test_slot_router_spreads_concurrent_requests_and_prefers_warm_hash():
    router = om.SlotRouter(8)
    assert router.snapshot() == {"n_slots": 8, "busy": [False] * 8,
                                 "active_hash": [None] * 8}
    # Eight concurrent requests occupy eight distinct slots.
    slots = [router.acquire("shared") for _ in range(8)]
    assert sorted(slots) == list(range(8))
    # A ninth request waits until one is released.
    try:
        router.acquire("shared", timeout=0.05)
        assert False, "expected timeout while all slots are busy"
    except TimeoutError:
        pass
    # Returning slot 3 with the matching hash makes the next request reuse it.
    router.release(3, syshash="shared")
    assert router.acquire("shared", timeout=0.1) == 3
    router.release(3, syshash="other")
    assert router.active_hash(3) == "other"
    # A request for a different warm hash picks that slot when free.
    router.release(5, syshash="warm")
    assert router.acquire("warm", timeout=0.1) == 5
    router.release(5)
    snap = router.snapshot()
    assert sum(snap["busy"]) == 6
    assert snap["busy"][3] is False and snap["busy"][5] is False
    assert snap["active_hash"][5] == "warm"


def test_slot_api_uses_requested_slot(monkeypatch):
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"n_saved": 12}).encode()

    def fake_urlopen(req, timeout=60):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        return _Resp()

    monkeypatch.setattr(om.urllib.request, "urlopen", fake_urlopen)
    res = om.slot_api(8097, "save", "sys_x.bin", slot=5)
    assert res["ok"] is True and res["n_tokens"] == 12
    assert seen["url"].endswith("/slots/5?action=save")
    assert seen["body"] == {"filename": "sys_x.bin"}


def _tool_msgs(name: str):
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    return base + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": name, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "result"},
    ]


def test_classify_and_choose_depth_by_tool_type():
    normal_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert om.classify_turn({"messages": normal_msgs}) == ("normal", "default", [])
    assert om.choose_depth({"messages": normal_msgs}) == (2, "default")

    assert om.classify_turn({"messages": _tool_msgs("read")})[0] == "tool_read"
    assert om.choose_depth({"messages": _tool_msgs("read")}) == (3, "tool-result:read")
    assert om.classify_turn({"messages": _tool_msgs("edit")})[0] == "tool_edit"
    assert om.choose_depth({"messages": _tool_msgs("edit")}) == (4, "tool-result:edit")
    assert om.classify_turn({"messages": _tool_msgs("bash")})[0] == "tool_edit"
    assert om.classify_turn({"messages": _tool_msgs("mystery")})[0] == "tool_edit"

    assistant_call = normal_msgs + [_tool_msgs("read")[-2]]
    assert om.classify_turn({"messages": assistant_call})[0] == "tool_read"
    new_user = _tool_msgs("read") + [{"role": "assistant", "content": "done"},
                                     {"role": "user", "content": "next"}]
    assert om.classify_turn({"messages": new_user}) == ("normal", "default", [])
    assert om.classify_turn({"messages": []})[0] == "normal"


def test_system_prompt_hash_is_stable_and_includes_tools():
    body = {"model": "qwen4-35b-a3b",
            "messages": [{"role": "system", "content": "sys"},
                         {"role": "user", "content": "hi"}]}
    h1 = om.system_prompt_hash(body)
    assert h1 and len(h1) == 16
    assert om.system_prompt_hash(dict(body)) == h1
    body2 = dict(body, messages=[{"role": "system", "content": "sys"},
                                 {"role": "user", "content": "different"}])
    assert om.system_prompt_hash(body2) == h1
    assert om.system_prompt_hash(dict(body, tools=[{"type": "function",
        "function": {"name": "read"}}])) != h1
    assert om.system_prompt_hash(dict(body, messages=[{"role": "user", "content": "hi"}])) is None


def test_adaptive_depth_explores_then_picks_best_throughput():
    a = om.AdaptiveDepth(normal_depth=2, read_depth=3, tool_depth=4, max_depth=8)
    assert a.candidates["normal"][0] == 2
    assert a.choose("normal") == (2, "base")
    a.record("normal", 2, {"predicted_per_second": 50.0, "draft_n": 10,
                           "draft_n_accepted": 6})
    assert a.choose("normal") == (3, "explore")
    a.record("normal", 3, {"predicted_per_second": 80.0, "draft_n": 12,
                           "draft_n_accepted": 6})
    assert a.choose("normal") == (1, "explore")
    a.record("normal", 1, {"predicted_per_second": 60.0, "draft_n": 8,
                           "draft_n_accepted": 6})
    assert a.choose("normal") == (4, "explore")
    a.record("normal", 4, {"predicted_per_second": 70.0, "draft_n": 16,
                           "draft_n_accepted": 6})
    depth, why = a.choose("normal")
    assert why == "ucb" and depth == 3  # highest measured throughput
    # Static mode stays on the base depth.
    static = om.AdaptiveDepth(2, 3, 4, 8, enabled=False)
    assert static.choose("normal") == (2, "static")


def test_extract_timings_from_sse_tail():
    tail = (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            b'data: {"choices":[],"timings":{"predicted_n":5,"predicted_per_second":74.5,'
            b'"draft_n":10,"draft_n_accepted":6}}\n\n'
            b'data: [DONE]\n\n')
    t = om.extract_timings_tail(tail)
    assert t["predicted_per_second"] == 74.5 and t["draft_n_accepted"] == 6


def test_kv_cache_index_and_prune(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "OUT_DIR", tmp_path)
    monkeypatch.setattr(om, "SLOT_DIR", tmp_path / "slots")
    monkeypatch.setattr(om, "KV_CACHE_INDEX", tmp_path / "kv_cache_index.json")
    (tmp_path / "slots").mkdir()
    for name in ("sys_a.bin", "sys_b.bin", "sys_c.bin", "sys_d.bin", "other.bin"):
        (tmp_path / "slots" / name).write_bytes(b"x")
    entries = {f"h{i}": {"filename": f"sys_{c}.bin", "created_at": float(i)}
               for i, c in enumerate("abcd")}
    kept, removed = om.prune_kv_cache(entries, keep=2)
    assert set(kept) == {"h2", "h3"}
    assert set(removed) == {"sys_a.bin", "sys_b.bin"}
    assert (tmp_path / "slots" / "other.bin").exists()
    om.save_kv_cache_index(kept)
    assert om.load_kv_cache_index() == kept


def test_cmd_help_and_install_uninstall_roundtrip(tmp_path, monkeypatch):
    snippet = tmp_path / "snippet.jsonc"
    monkeypatch.setattr(om, "SNIPPET_PATH", snippet)
    monkeypatch.setattr(om, "OUT_DIR", tmp_path)

    cfg = tmp_path / "opencode.jsonc"
    cfg.write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "experimental": {"subagent_depth": 3},
    }) + "\n", encoding="utf-8")

    assert om.install_config(cfg) == cfg
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert saved["experimental"] == {"subagent_depth": 3}
    assert saved["providers"]["local-qwen"]["models"]["qwen4-35b-a3b"]["modelID"] == "qwen4-35b-a3b"
    assert list(tmp_path.glob("opencode.jsonc.bak.*"))
    assert json.loads(snippet.read_text(encoding="utf-8"))["providers"]["local-qwen"]

    assert om.uninstall_config(cfg) == cfg
    after = json.loads(cfg.read_text(encoding="utf-8"))
    assert after["experimental"] == {"subagent_depth": 3}
    assert "providers" not in after
