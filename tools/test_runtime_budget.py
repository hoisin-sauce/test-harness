"""CPU tests for runtime context budgeting and reasoning budget wiring."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import longscope_twoagent as ta  # noqa: E402


class _Resp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.body).encode()


def _capture_chat(monkeypatch):
    seen: list[dict] = []

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode())
        seen.append(body)
        return _Resp({
            "timings": {"prompt_n": 10, "predicted_n": 2},
            "choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "{}", "reasoning_content": "r"}}],
        })

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    return seen


def test_server_cmd_custom_port_honors_explicit_kv_unified(monkeypatch):
    for key in ("HARNESS_KV_UNIFIED", "HARNESS_PLANNER_KV_UNIFIED",
                "HARNESS_KV_UNIFIED_PER_SLOT",
                "HARNESS_PLANNER_KV_UNIFIED_PER_SLOT",
                "HARNESS_PROFILE", "HARNESS_PLANNER_PROFILE"):
        monkeypatch.delenv(key, raising=False)

    # Custom port resolves to the planner prefix, but an explicit global
    # HARNESS_KV_UNIFIED setting must still reach the launched server.
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "1")
    cmd = ta.server_cmd(8117, 131072, Path("m.gguf"), None, npar=10)
    assert "--kv-unified" in cmd
    assert "--kv-unified-per-slot" not in cmd

    monkeypatch.setenv("HARNESS_KV_UNIFIED_PER_SLOT", "32768")
    cmd = ta.server_cmd(8117, 131072, Path("m.gguf"), None, npar=10)
    assert cmd[cmd.index("--kv-unified-per-slot") + 1] == "32768"

    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    cmd = ta.server_cmd(8117, 131072, Path("m.gguf"), None, npar=10)
    assert "--kv-unified" not in cmd
    assert "--kv-unified-per-slot" not in cmd


def test_chat_reasoning_sends_reasoning_budget_and_clamps_to_slot(monkeypatch):
    seen = _capture_chat(monkeypatch)
    for key in ("HARNESS_TOP_P", "HARNESS_SEED",
                "HARNESS_DESIGN_REASONING_BUDGET",
                "HARNESS_DESIGN_REASONING_BUDGET_MESSAGE",
                "HARNESS_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HARNESS_CTX", "4096")
    monkeypatch.setenv("HARNESS_NP", "4")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    monkeypatch.setenv("HARNESS_CONTEXT_SAFETY_MARGIN", "64")
    monkeypatch.setenv("HARNESS_DESIGN_ENABLE_THINKING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING_BUDGET_MESSAGE",
                       "Stop thinking and answer now.")
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"}]
    ta.chat_reasoning(8091, msgs, 10000, reasoning_budget_tokens=2000)
    body = seen[-1]
    # Non-unified slot is 4096 / 4 = 1024 tokens; prompt estimation and
    # safety margin must clamp the huge requested max_tokens.
    assert 0 < body["max_tokens"] <= 1024
    assert body["max_tokens"] < 10000
    assert body["reasoning_budget_tokens"] == min(2000, body["max_tokens"] - 1)
    assert body["reasoning_budget_message"] == "Stop thinking and answer now."


def test_chat_for_design_reserves_answer_tokens_from_reasoning(monkeypatch):
    seen = _capture_chat(monkeypatch)
    for key in ("HARNESS_TOP_P", "HARNESS_SEED",
                "HARNESS_DESIGN_REASONING_BUDGET",
                "HARNESS_DESIGN_REASONING_BUDGET_MESSAGE",
                "HARNESS_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HARNESS_CTX", "4096")
    monkeypatch.setenv("HARNESS_NP", "4")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    monkeypatch.setenv("HARNESS_CONTEXT_SAFETY_MARGIN", "64")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING_EXTRA", "5000")
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"}]
    ta.chat_for_design(8091, msgs, 100)
    body = seen[-1]
    assert 100 < body["max_tokens"] <= 1024
    assert body["reasoning_budget_tokens"] < body["max_tokens"]
    assert body["max_tokens"] - body["reasoning_budget_tokens"] >= 100


def test_chat_for_design_unified_mode_uses_shared_pool(monkeypatch):
    seen = _capture_chat(monkeypatch)
    for key in ("HARNESS_TOP_P", "HARNESS_SEED",
                "HARNESS_DESIGN_REASONING_BUDGET",
                "HARNESS_DESIGN_REASONING_BUDGET_MESSAGE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HARNESS_CTX", "32768")
    monkeypatch.setenv("HARNESS_NP", "8")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "1")
    monkeypatch.setenv("HARNESS_CONTEXT_SAFETY_MARGIN", "64")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING_EXTRA", "3000")
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "u"}]
    ta.chat_for_design(8091, msgs, 700)
    body = seen[-1]
    # Unified KV exposes the whole shared pool, not ctx / n_parallel.
    assert body["max_tokens"] == 3700
    assert body["reasoning_budget_tokens"] == 3000


def test_chat_options_are_per_call_without_env_mutation(monkeypatch):
    from harness.runtime.transport import ChatOptions
    seen = _capture_chat(monkeypatch)
    monkeypatch.setenv("HARNESS_CHAT_MODEL", "global-model")
    monkeypatch.setenv("HARNESS_DESIGN_ENABLE_THINKING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING_BUDGET_MESSAGE",
                       "env message")
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": "u"}]
    opts = ChatOptions(model="per-call-model", enable_thinking=False,
                       temperature=0.7, top_k=5, seed=42)
    ta.chat_reasoning(8091, msgs, 50, options=opts)
    body = seen[-1]
    assert body["model"] == "per-call-model"
    assert body["temperature"] == 0.7
    assert body["top_k"] == 5
    assert body["seed"] == 42
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_tokens" not in body
    assert "reasoning_budget_message" not in body
    # Environment remains untouched by per-call options.
    assert os.environ["HARNESS_CHAT_MODEL"] == "global-model"
    assert os.environ["HARNESS_DESIGN_ENABLE_THINKING"] == "1"


def test_chat_for_design_options_disable_supervisor_thinking_per_call(
        monkeypatch):
    from harness.runtime.transport import ChatOptions
    seen = _capture_chat(monkeypatch)
    for key in ("HARNESS_TOP_P", "HARNESS_SEED",
                "HARNESS_DESIGN_REASONING_BUDGET",
                "HARNESS_DESIGN_REASONING_BUDGET_MESSAGE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HARNESS_DESIGN_REASONING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_ENABLE_THINKING", "1")
    monkeypatch.setenv("HARNESS_CTX", "4096")
    monkeypatch.setenv("HARNESS_NP", "4")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    msgs = [{"role": "system", "content": "review"},
            {"role": "user", "content": "task"}]
    ta.chat_for_design(8091, msgs, 100,
                       options=ChatOptions(model="review-model",
                                           enable_thinking=False))
    body = seen[-1]
    assert body["model"] == "review-model"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_tokens" not in body
    assert os.environ["HARNESS_DESIGN_ENABLE_THINKING"] == "1"


def test_chat_raw_fallback_preserves_multi_turn_history(monkeypatch):
    seen = {}

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                  slot=None, cancel=None):
        seen["prompt"] = prompt
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(ta, "_post", fake_post)
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
        {"role": "assistant", "content": '{"read":["a.py"]}'},
        {"role": "user", "content": "TOOL RESULT:\nA"},
    ]
    ta.chat(8091, msgs, 10)
    prompt = seen["prompt"]
    assert "SYS" in prompt and "TASK" in prompt
    assert '{"read":["a.py"]}' in prompt
    assert "TOOL RESULT:\nA" in prompt
    assert "ASSISTANT:" in prompt and "USER:" in prompt

