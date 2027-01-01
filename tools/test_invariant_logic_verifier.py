"""Neutral CPU tests for the constrained logic-verifier plumbing/provider."""
from __future__ import annotations

import json
import math
import socket

import pytest

from harness.invariant.support import logic_verifier as lv
from harness.invariant.support import logic_verifier_provider as lvp


def _seg(seg_id: str = "t:1-1", text: str = "assert value == 2",
         kind: str = "assertion") -> dict:
    return {"segment_id": seg_id, "kind": kind, "text": text}


def _probs(approve: float, disapprove: float, unsupported: float) -> dict:
    return {"approve": approve, "disapprove": disapprove,
            "unsupported": unsupported}


class _BadProvider:
    scorer = "bad:v1"
    model_id = "bad-model"

    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.calls = 0

    def score_segments(self, segments, context=None):
        self.calls += 1
        return self.payload


def test_label_grammar_and_exact_parsing():
    assert lv.LABELS == ("APPROVE", "DISAPPROVE", "UNSUPPORTED")
    assert [label.value for label in lv.VerifierLabel] == list(lv.LABELS)
    for label in lv.LABELS:
        assert lv.parse_label(label) == label
        assert lv.parse_label("  " + label + "\n") == label
        assert lv.canonical_label(label.lower()) == label
    for bad in ("", "approve", "APPROVE because consistent", "APPROVE.",
                "DISAPPROVED", "MAYBE", None, 3):
        assert lv.parse_label(bad) is None


def test_probability_normalization_and_validation():
    probs = lv.normalize_probabilities({
        "APPROVE": 2, "disapprove": 1, "unsupported": 1, "OTHER": 99})
    assert list(probs.keys()) == list(lv.LABEL_KEYS)
    assert probs == pytest.approx(_probs(0.5, 0.25, 0.25))
    assert lv.validate_probabilities(probs)
    assert not lv.validate_probabilities(_probs(0.5, 0.5, 0.5))
    assert not lv.validate_probabilities({"approve": 0.5, "disapprove": 0.5})
    assert not lv.validate_probabilities({"approve": 0.5, "disapprove": 0.5,
                                          "unsupported": 0.5, "extra": 0.0})
    assert lv.normalize_probabilities({"APPROVE": 0.5, "DISAPPROVE": 0.5}) is None
    assert lv.normalize_probabilities({
        "APPROVE": 1.0, "DISAPPROVE": 0.0,
        "UNSUPPORTED": float("nan")}) is None
    assert lv.normalize_probabilities({
        "APPROVE": 1.0, "DISAPPROVE": 0.0,
        "UNSUPPORTED": float("inf")}) is None
    assert lv.normalize_probabilities({
        "APPROVE": -1.0, "DISAPPROVE": 1.0, "UNSUPPORTED": 1.0}) is None
    assert lv.normalize_probabilities({
        "APPROVE": True, "DISAPPROVE": 0.0, "UNSUPPORTED": 0.0}) is None
    assert lv.normalize_probabilities({
        "APPROVE": 0.5, "DISAPPROVE": None, "UNSUPPORTED": 0.5}) is None
    assert lv.normalize_probabilities((1, 1, 2)) == pytest.approx(
        _probs(0.25, 0.25, 0.5))
    log_raw = {"APPROVE": math.log(0.2), "DISAPPROVE": math.log(0.7),
               "UNSUPPORTED": math.log(0.1)}
    assert lv.normalize_probabilities(log_raw, log_scale=True) == pytest.approx(
        _probs(0.2, 0.7, 0.1))
    assert lv.normalize_probabilities(_probs(0.2, 0.7, 0.1), log_scale=True) is None


def test_entropy_margin_and_top_label():
    uniform = _probs(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    assert lv.compute_entropy(uniform) == pytest.approx(math.log2(3))
    assert lv.compute_margin(uniform) == pytest.approx(0.0)
    skewed = _probs(0.1, 0.8, 0.1)
    assert lv.compute_entropy(skewed) == pytest.approx(0.921928, abs=1e-5)
    assert lv.compute_margin(skewed) == pytest.approx(0.7)
    assert lv.top_label(skewed) == "DISAPPROVE"
    metrics = lv.score_metrics(skewed)
    assert metrics["label"] == "DISAPPROVE"
    assert metrics["entropy"] == pytest.approx(0.921928, abs=1e-5)
    assert metrics["margin"] == pytest.approx(0.7)
    assert lv.compute_entropy({"approve": 0.5}) is None
    assert lv.compute_margin({"approve": float("nan")}) is None
    assert lv.top_label({"approve": -1, "disapprove": 1, "unsupported": 1}) is None
    assert lv.score_metrics({"approve": 0.5}) is None


def test_score_record_schema_and_factories():
    seg = _seg()
    score = lv.make_scored_score(
        seg, _probs(0.1, 0.8, 0.1), scorer="prompted:v1", model_id="m1",
        budget_used={"segments": 1, "tokens": 240})
    rec = score.to_dict()
    required = {"segment_id", "kind", "labels", "entropy", "margin",
                "scorer", "model_id", "budget_used", "status", "calibrated"}
    assert required <= set(rec)
    assert rec["segment_id"] == seg["segment_id"]
    assert rec["kind"] == "assertion"
    assert rec["labels"] == pytest.approx(_probs(0.1, 0.8, 0.1))
    assert rec["entropy"] == pytest.approx(0.921928, abs=1e-5)
    assert rec["margin"] == pytest.approx(0.7)
    assert rec["scorer"] == "prompted:v1" and rec["model_id"] == "m1"
    assert rec["budget_used"] == {"segments": 1, "tokens": 240}
    assert rec["status"] == lv.STATUS_SCORED
    assert rec["label"] == "DISAPPROVE" and rec["calibrated"] is True
    assert json.loads(json.dumps(rec)) == rec
    assert lv.VerifierScore.from_dict(rec).to_dict() == rec

    label_only = lv.make_label_only_score(seg, "APPROVE", scorer="prompted:v1")
    assert label_only.status == lv.STATUS_LABEL_ONLY
    assert label_only.label == "APPROVE" and label_only.labels is None
    assert label_only.entropy is None and label_only.margin is None
    assert label_only.calibrated is False
    unsupported_label = lv.make_label_only_score(seg, "UNSUPPORTED", scorer="x")
    assert unsupported_label.status == lv.STATUS_UNSUPPORTED
    assert unsupported_label.label == "UNSUPPORTED"
    bad = lv.make_scored_score(seg, {"approve": 1.0}, scorer="x")
    assert bad.status == lv.STATUS_UNSUPPORTED and bad.labels is None
    assert bad.label == "UNSUPPORTED"
    err = lv.make_unsupported_score(seg, status=lv.STATUS_ERROR, detail="boom")
    assert err.status == lv.STATUS_ERROR and err.label == "UNSUPPORTED"
    assert err.labels is None and err.calibrated is False and err.detail == "boom"


def test_provider_output_parsing_exact_labels_and_probabilities():
    parsed = lvp.parse_provider_output("APPROVE")
    assert parsed.status == lv.STATUS_LABEL_ONLY
    assert parsed.label == "APPROVE" and parsed.labels is None
    assert lvp.parse_provider_output(" DISAPPROVE\n").label == "DISAPPROVE"
    for bad in ("approve", "APPROVE because consistent", "", "UNKNOWN"):
        result = lvp.parse_provider_output(bad)
        assert result.status == lv.STATUS_UNSUPPORTED
        assert result.labels is None
    assert lvp.parse_provider_output("UNSUPPORTED").status == lv.STATUS_UNSUPPORTED

    parsed_json = lvp.parse_provider_output(json.dumps({"label": "APPROVE"}))
    assert parsed_json.status == lv.STATUS_LABEL_ONLY
    assert parsed_json.label == "APPROVE"

    parsed_probs = lvp.parse_provider_output({
        "probabilities": {"APPROVE": 2, "DISAPPROVE": 6, "UNSUPPORTED": 2},
        "tokens": 42})
    assert parsed_probs.status == lv.STATUS_SCORED
    assert parsed_probs.label == "DISAPPROVE"
    assert parsed_probs.labels == pytest.approx(_probs(0.2, 0.6, 0.2))
    assert parsed_probs.tokens == 42

    parsed_log = lvp.parse_provider_output({"logprobs": {
        "APPROVE": math.log(0.2), "DISAPPROVE": math.log(0.7),
        "UNSUPPORTED": math.log(0.1)}})
    assert parsed_log.status == lv.STATUS_SCORED
    assert parsed_log.label == "DISAPPROVE"
    assert parsed_log.labels == pytest.approx(_probs(0.2, 0.7, 0.1))

    parsed_tokens = lvp.parse_provider_output({"token_probabilities": [
        {"token": "APPROVE", "logprob": math.log(0.1)},
        {"token": "DISAPPROVE", "logprob": math.log(0.8)},
        {"token": "UNSUPPORTED", "logprob": math.log(0.1)},
        {"token": "OTHER", "logprob": -0.01},
    ]})
    assert parsed_tokens.status == lv.STATUS_SCORED
    assert parsed_tokens.labels == pytest.approx(_probs(0.1, 0.8, 0.1))

    direct = lvp.parse_provider_output(_probs(0.1, 0.8, 0.1))
    assert direct.status == lv.STATUS_SCORED and direct.label == "DISAPPROVE"

    malformed_cases = [
        {"probabilities": {"APPROVE": 0.5}, "label": "APPROVE"},
        {"probabilities": {"APPROVE": float("nan"), "DISAPPROVE": 0.5,
                           "UNSUPPORTED": 0.5}},
        {"logprobs": {"APPROVE": 0.5, "DISAPPROVE": 0.2,
                      "UNSUPPORTED": -1.0}},
        {"probabilities": "not-a-map"},
        "{bad json",
    ]
    for raw in malformed_cases:
        result = lvp.parse_provider_output(raw)
        assert result.status == lv.STATUS_UNSUPPORTED
        assert result.labels is None


def test_prompted_provider_builds_bounded_public_prompt_and_uses_injected_call():
    captured: dict = {}

    def fake_chat(messages, max_tokens=None):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        return "APPROVE"

    provider = lvp.PromptedVerifierProvider(
        fake_chat, model_id="m-test", max_segment_chars=80)
    context = lvp.build_public_context(
        {"exports": [{
            "module": "pkg.mod", "symbol": "fn", "returns": "int",
            "behavior": ["returns x + 1"]}]},
        [{"id": "I1", "statement": "returned value equals input plus one"}],
        {"name": "test_alpha",
         "code": "def test_alpha():\n    assert fn(1) == 2\n"},
        context_chars=1000)
    context["hidden_gold"] = "DO_NOT_LEAK"
    segment = {"segment_id": "test_alpha:2-2", "kind": "assertion",
               "text": "assert fn(1) == 2"}
    results = provider.score_segments([segment], {**context, "max_tokens": 64})
    assert len(results) == 1
    score = results[0]
    assert score.status == lv.STATUS_LABEL_ONLY
    assert score.label == "APPROVE" and score.labels is None
    assert score.calibrated is False
    messages = captured["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "PUBLIC CONTRACT EXCERPT" in user and "returns x + 1" in user
    assert "INVARIANT EXCERPT" in user
    assert "returned value equals input plus one" in user
    assert "TEST NAME: test_alpha" in user
    assert "assert fn(1) == 2" in user
    assert "DO_NOT_LEAK" not in user
    assert "DO_NOT_LEAK" not in messages[0]["content"]
    assert "exactly one label token" in messages[0]["content"]
    for label in lv.LABELS:
        assert label in messages[0]["content"]
    assert captured["max_tokens"] == 64

    long_provider = lvp.PromptedVerifierProvider(
        lambda msgs, max_tokens=None: "UNSUPPORTED", max_segment_chars=50)
    prompt = long_provider.build_prompt(
        {"segment_id": "s", "kind": "assertion", "text": "x" * 400}, {})
    assert "x" * 51 not in prompt[1]["content"]


def test_prompted_provider_without_scorer_or_with_errors_is_unsupported():
    segment = _seg("s1")
    no_fn = lvp.PromptedVerifierProvider(None)
    result = no_fn.score_segments([segment], {})[0]
    assert result.status == lv.STATUS_UNSUPPORTED
    assert result.labels is None and result.detail == "no_scorer_configured"

    def timeout_fn(messages, max_tokens=None):
        raise TimeoutError("slow")

    timeout_res = lvp.PromptedVerifierProvider(
        timeout_fn).score_segments([segment], {})[0]
    assert timeout_res.status == lv.STATUS_TIMEOUT
    assert timeout_res.label == "UNSUPPORTED"
    assert timeout_res.labels is None and timeout_res.calibrated is False

    def error_fn(messages, max_tokens=None):
        raise RuntimeError("down")

    error_res = lvp.PromptedVerifierProvider(
        error_fn).score_segments([segment], {})[0]
    assert error_res.status == lv.STATUS_ERROR
    assert error_res.label == "UNSUPPORTED"

    unknown_res = lvp.PromptedVerifierProvider(
        lambda messages, max_tokens=None: "maybe").score_segments(
            [segment], {})[0]
    assert unknown_res.status == lv.STATUS_UNSUPPORTED
    assert unknown_res.labels is None


def test_fake_provider_is_deterministic():
    responses = {
        "a:1-1": "APPROVE",
        "a:2-2": {"probabilities": _probs(0.1, 0.8, 0.1), "tokens": 25},
    }
    provider = lvp.FakeVerifierProvider(responses, model_id="fake-m")
    segments = [_seg("a:1-1"), _seg("a:2-2"), _seg("a:3-3")]
    first = [s.to_dict() for s in provider.score_segments(
        segments, {"test_name": "a"})]
    second = [s.to_dict() for s in provider.score_segments(
        segments, {"test_name": "a"})]
    assert first == second
    assert provider.call_count == 6
    assert first[0]["status"] == lv.STATUS_LABEL_ONLY
    assert first[0]["label"] == "APPROVE"
    assert first[1]["status"] == lv.STATUS_SCORED
    assert first[1]["labels"]["disapprove"] == pytest.approx(0.8)
    assert first[1]["budget_used"]["tokens"] == 25
    assert first[2]["status"] == lv.STATUS_UNSUPPORTED
    assert first[2]["model_id"] == "fake-m"


def test_default_off_config_and_no_provider_calls():
    config = lv.LogicVerifierConfig()
    assert config.mode == "off"
    assert config.calibration_validated is False
    assert config.block_threshold is None
    assert not lv.is_enabled(config)
    assert lv.config_from_env({}).mode == "off"
    assert lv.config_from_env(
        {"HARNESS_LOGIC_VERIFIER_MODE": "bogus"}).mode == "off"
    env_cfg = lv.config_from_env({
        "HARNESS_LOGIC_VERIFIER_MODE": "warn",
        "HARNESS_LOGIC_VERIFIER_MAX_SEGMENTS": "2",
        "HARNESS_LOGIC_VERIFIER_TIMEOUT_S": "3.5",
    })
    assert env_cfg.mode == "warn" and env_cfg.max_segments == 2
    assert env_cfg.timeout_s == pytest.approx(3.5)

    def fail_call(segment, context):
        raise AssertionError("provider must not be called")

    provider = lvp.FakeVerifierProvider(fail_call)
    res = lv.verify_test_segments(
        "t", [_seg("t:1-1")], {"test_name": "t"}, provider=provider,
        config=config)
    assert res["enabled"] is False and res["mode"] == "off"
    assert res["action"] == "none" and res["scores"] == []
    assert res["blocking"] == [] and res["warnings"] == []
    assert provider.call_count == 0

    tests = [{"name": "t", "code": "def test_t():\n    assert 1 == 1\n"}]
    hook = lv.verify_tests_public(tests, provider=provider, config=config)
    assert hook["ok"] is True and hook["enabled"] is False
    assert hook["results"] == [] and hook["warnings"] == []
    assert provider.call_count == 0


def test_budget_caps_segments_and_tokens():
    segments = [_seg(f"t:{i}-{i}", f"assert value == {i}") for i in range(1, 5)]
    provider = lvp.FakeVerifierProvider({"t:1-1": "APPROVE",
                                         "t:2-2": "APPROVE"})
    config = lv.LogicVerifierConfig(mode="warn", max_segments=2)
    res = lv.verify_test_segments(
        "t", segments, {"test_name": "t"}, provider=provider, config=config)
    assert len(res["scores"]) == 2 and provider.call_count == 2
    assert len(res["skipped"]) == 2
    assert all(item["reason"] == "max_segments_budget"
               for item in res["skipped"])

    token_provider = lvp.FakeVerifierProvider(
        lambda segment, ctx: {
            "probabilities": _probs(0.1, 0.2, 0.7), "tokens": 50},
        tokens_per_segment=50)
    token_cfg = lv.LogicVerifierConfig(
        mode="warn", max_total_tokens=100, max_tokens_per_segment=80)
    token_res = lv.verify_test_segments(
        "t", segments[:3], {}, provider=token_provider, config=token_cfg)
    assert len(token_res["scores"]) == 2
    assert token_res["skipped"] == [
        {"segment_id": "t:3-3", "reason": "token_budget"}]
    assert [call["max_tokens"] for call in token_provider.calls] == [80, 50]
    assert token_res["budget_used"]["tokens"] == 100
    assert token_res["budget_used"]["segments"] == 2


def test_scorer_errors_timeouts_and_slow_calls_fail_open():
    segment = _seg("t:1-1")
    block_cfg = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=0.5)
    for exc, expected in (
            (TimeoutError("slow"), lv.STATUS_TIMEOUT),
            (RuntimeError("down"), lv.STATUS_ERROR),
            (ValueError("bad"), lv.STATUS_ERROR)):
        provider = lvp.FakeVerifierProvider({segment["segment_id"]: exc})
        res = lv.verify_test_segments(
            "t", [segment], {}, provider=provider, config=block_cfg)
        assert res["mode"] == "block"
        assert res["blocking"] == [] and res["action"] == "none"
        assert res["scores"][0]["status"] == expected
        assert res["scores"][0]["label"] == "UNSUPPORTED"
        assert res["scores"][0]["labels"] is None
        assert res["scores"][0]["calibrated"] is False

    retry_provider = lvp.FakeVerifierProvider(
        {segment["segment_id"]: RuntimeError("always down")})
    retry_res = lv.verify_test_segments(
        "t", [segment], {}, provider=retry_provider,
        config=lv.LogicVerifierConfig(mode="warn", max_retries=2))
    assert retry_provider.call_count == 3
    assert retry_res["scores"][0]["status"] == lv.STATUS_ERROR

    now = [0.0]

    def slow_call(seg, ctx):
        now[0] += 5.0
        return {"probabilities": _probs(0.1, 0.9, 0.0)}

    slow_provider = lvp.FakeVerifierProvider(slow_call)
    timeout_cfg = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=0.5,
        timeout_s=1.0)
    slow_res = lv.verify_test_segments(
        "t", [segment], {}, provider=slow_provider, config=timeout_cfg,
        clock=lambda: now[0])
    assert slow_res["scores"][0]["status"] == lv.STATUS_TIMEOUT
    assert slow_res["scores"][0]["labels"] is None
    assert slow_res["blocking"] == [] and slow_res["action"] == "none"


def test_cache_keying_hit_and_error_not_cached():
    key1 = lv.cache_key(
        scorer="s", model_id="m", prompt_version="v1",
        prompt_text="prompt-a", segment_id="t:1-1",
        segment_text="assert x == 1")
    key_same = lv.cache_key(
        scorer="s", model_id="m", prompt_version="v1",
        prompt_text="prompt-a", segment_id="t:1-1",
        segment_text="assert x == 1")
    key_prompt = lv.cache_key(
        scorer="s", model_id="m", prompt_version="v1",
        prompt_text="prompt-b", segment_id="t:1-1",
        segment_text="assert x == 1")
    key_segment = lv.cache_key(
        scorer="s", model_id="m", prompt_version="v1",
        prompt_text="prompt-a", segment_id="t:1-1",
        segment_text="assert x == 2")
    key_version = lv.cache_key(
        scorer="s", model_id="m", prompt_version="v2",
        prompt_text="prompt-a", segment_id="t:1-1",
        segment_text="assert x == 1")
    assert key1 == key_same
    assert len({key1, key_prompt, key_segment, key_version}) == 4

    segment = _seg("t:1-1")
    cache = lv.VerifierCache(max_entries=4)
    provider = lvp.FakeVerifierProvider({
        "t:1-1": {"probabilities": _probs(0.2, 0.6, 0.2), "tokens": 33}})
    config = lv.LogicVerifierConfig(mode="warn")
    first = lv.verify_test_segments(
        "t", [segment], {"test_name": "t"}, provider=provider,
        config=config, cache=cache)
    second = lv.verify_test_segments(
        "t", [segment], {"test_name": "t"}, provider=provider,
        config=config, cache=cache)
    assert provider.call_count == 1
    assert first["scores"][0]["cache_hit"] is False
    assert second["scores"][0]["cache_hit"] is True
    assert second["scores"][0]["status"] == lv.STATUS_SCORED
    assert second["budget_used"]["tokens"] == 0
    assert second["budget_used"]["cache_hits"] == 1
    assert cache.hits == 1 and cache.misses == 1

    attempts = {"n": 0}

    def flaky(segment_arg, ctx):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("first slow")
        return "APPROVE"

    cache2 = lv.VerifierCache()
    flaky_provider = lvp.FakeVerifierProvider(flaky)
    r1 = lv.verify_test_segments(
        "t", [_seg("t:9-9")], {}, provider=flaky_provider, config=config,
        cache=cache2)
    r2 = lv.verify_test_segments(
        "t", [_seg("t:9-9")], {}, provider=flaky_provider, config=config,
        cache=cache2)
    assert r1["scores"][0]["status"] == lv.STATUS_TIMEOUT
    assert r2["scores"][0]["status"] == lv.STATUS_LABEL_ONLY
    assert r2["scores"][0]["label"] == "APPROVE"
    assert flaky_provider.call_count == 2

    bounded = lv.VerifierCache(max_entries=2)
    score = lv.make_label_only_score(_seg(), "APPROVE", scorer="x")
    bounded.put("a", score)
    bounded.put("b", score)
    bounded.put("c", score)
    assert len(bounded) == 2
    assert bounded.get("a") is None and bounded.get("b") is not None


def test_modes_thresholds_and_block_calibration_gate():
    segment = _seg("t:1-1")
    high = {"probabilities": _probs(0.1, 0.8, 0.1)}
    mid = {"probabilities": _probs(0.2, 0.6, 0.2)}

    warn_cfg = lv.LogicVerifierConfig(mode="warn", warn_threshold=0.5)
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": mid}),
        config=warn_cfg)
    assert res["action"] == "warn" and res["warnings"]
    assert res["escalations"] == [] and res["blocking"] == []

    esc_cfg = lv.LogicVerifierConfig(
        mode="escalate", warn_threshold=0.5, escalate_threshold=0.7)
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": high}),
        config=esc_cfg)
    assert res["action"] == "escalate" and res["escalations"]
    assert res["blocking"] == [] and res["escalations"][0]["test"] == "t"

    uncalibrated = lv.LogicVerifierConfig(
        mode="block", block_threshold=0.5, calibration_validated=False,
        warn_threshold=0.5, escalate_threshold=0.7)
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": high}),
        config=uncalibrated)
    assert res["mode"] == "escalate"
    assert "block_requires_calibration" in res["notes"]
    assert res["blocking"] == [] and res["action"] == "escalate"

    no_threshold = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=None,
        warn_threshold=0.5, escalate_threshold=0.7)
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": high}),
        config=no_threshold)
    assert res["mode"] == "escalate"
    assert "block_requires_explicit_threshold" in res["notes"]
    assert res["blocking"] == []

    block_cfg = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=0.7,
        warn_threshold=0.5, escalate_threshold=0.6)
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": high}),
        config=block_cfg)
    assert res["mode"] == "block" and res["action"] == "block"
    assert res["blocking"]
    assert res["blocking"][0]["rule"] == "logic_verifier_block"
    assert res["blocking"][0]["segment_id"] == "t:1-1"

    res = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": mid}),
        config=block_cfg)
    assert res["blocking"] == [] and res["action"] == "escalate"

    res = lv.verify_test_segments(
        "t", [segment], {},
        provider=lvp.FakeVerifierProvider({"t:1-1": "DISAPPROVE"}),
        config=block_cfg)
    assert res["action"] == "warn" and res["warnings"]
    assert res["escalations"] == [] and res["blocking"] == []
    assert res["scores"][0]["status"] == lv.STATUS_LABEL_ONLY
    assert res["scores"][0]["labels"] is None


def test_aggregation_top_k_max_risk_and_counts():
    scores = [
        lv.make_scored_score(
            _seg("s1"), _probs(0.05, 0.9, 0.05), scorer="s").to_dict(),
        lv.make_scored_score(
            _seg("s2"), _probs(0.1, 0.8, 0.1), scorer="s").to_dict(),
        lv.make_scored_score(
            _seg("s3"), _probs(0.2, 0.7, 0.1), scorer="s").to_dict(),
        lv.make_scored_score(
            _seg("s4"), _probs(0.8, 0.1, 0.1), scorer="s").to_dict(),
        lv.make_label_only_score(_seg("s5"), "DISAPPROVE", scorer="s").to_dict(),
        lv.make_unsupported_score(_seg("s6"), detail="x").to_dict(),
        lv.make_unsupported_score(
            _seg("s7"), status=lv.STATUS_TIMEOUT, detail="t").to_dict(),
    ]
    agg = lv.aggregate_scores(
        scores, top_k=2, warn_threshold=0.5, escalate_threshold=0.75,
        block_threshold=0.85)
    assert agg["max_disapprove"] == pytest.approx(0.9)
    assert agg["max_risk"] == pytest.approx(0.9)
    assert agg["top_k_disapprove"] == pytest.approx([0.9, 0.8])
    assert agg["top_k_mean_disapprove"] == pytest.approx(0.85)
    assert agg["numeric_count"] == 4
    assert agg["label_only_disapprove_count"] == 1
    assert len(agg["warn_flags"]) == 4
    assert len(agg["escalate_flags"]) == 2
    assert len(agg["block_flags"]) == 1
    assert agg["unsupported_count"] == 1 and agg["timeout_count"] == 1
    empty = lv.aggregate_scores([])
    assert empty["max_disapprove"] == 0.0
    assert empty["top_k_disapprove"] == [] and empty["numeric_count"] == 0


def test_segments_context_and_public_hook():
    test = {"name": "test_alpha", "code": (
        "def test_alpha():\n"
        "    assert 1 + 1 == 2\n"
        "    with pytest.raises(ValueError):\n"
        "        int('x')\n")}
    segments = lvp.segments_from_test(test, max_segments=2)
    assert len(segments) == 2
    assert all(item["kind"] == "assertion" for item in segments)
    assert segments[0]["segment_id"].startswith("test_alpha:")
    assert "assert 1 + 1 == 2" in segments[0]["text"]
    assert len(lvp.segments_from_test(test, max_segments=1)) == 1
    explicit = lvp.segments_from_test({
        "name": "t",
        "segments": [{"segment_id": "x:1-1", "kind": "param_row",
                      "text": "row"}],
    })
    assert explicit[0]["segment_id"] == "x:1-1"
    assert explicit[0]["kind"] == "param_row"

    ctx = lvp.build_public_context(
        {"exports": [{
            "module": "pkg.mod", "symbol": "fn", "signature": "fn(x)",
            "returns": "int", "behavior": ["returns x"],
            "raises": ["ValueError"]}]},
        {"id": "I1", "statement": "fn returns its input"},
        test, context_chars=300)
    assert ctx["test_name"] == "test_alpha"
    assert "pkg.mod" in ctx["contract_excerpt"]
    assert "ValueError" in ctx["contract_excerpt"]
    assert "I1: fn returns its input" in ctx["invariant_excerpt"]
    assert len(ctx["contract_excerpt"]) <= 300
    assert len(ctx["test_excerpt"]) <= 300

    provider = lvp.FakeVerifierProvider({
        "test_alpha:2-2": {"probabilities": _probs(0.1, 0.8, 0.1)}})
    config = lv.LogicVerifierConfig(mode="warn", warn_threshold=0.5)
    out = lv.verify_tests_public(
        [test, {"name": "blocked",
                "code": "def test_blocked():\n    assert True\n"}],
        provider=provider, config=config, skip_tests={"blocked"})
    assert out["ok"] is True and out["enabled"] is True
    assert out["mode"] == "warn" and len(out["results"]) == 1
    assert out["results"][0]["test"] == "test_alpha"
    assert out["warnings"]
    assert all(item["test"] == "test_alpha" for item in out["warnings"])
    assert any(note == "skipped_test:blocked" for note in out["notes"])

    empty_out = lv.verify_tests_public(
        [{"name": "empty", "code": ""}], provider=provider, config=config)
    assert any(note == "no_segments:empty" for note in empty_out["notes"])


def test_public_hook_block_mode_only_when_calibrated():
    tests = [{"name": "t", "code": "def test_t():\n    assert 1 == 2\n"}]
    high = {"probabilities": _probs(0.05, 0.9, 0.05)}
    provider = lvp.FakeVerifierProvider({"t:2-2": high})
    uncal = lv.LogicVerifierConfig(
        mode="block", block_threshold=0.5, calibration_validated=False)
    out = lv.verify_tests_public(tests, provider=provider, config=uncal)
    assert out["ok"] is True and out["blocking"] == []
    assert out["mode"] == "escalate"
    cal = lv.LogicVerifierConfig(
        mode="block", block_threshold=0.5, calibration_validated=True)
    out = lv.verify_tests_public(tests, provider=provider, config=cal)
    assert out["ok"] is False and out["blocking"]
    assert out["mode"] == "block"
    assert out["blocking"][0]["test"] == "t"
    assert out["blocking"][0]["rule"] == "logic_verifier_block"


def test_malformed_provider_outputs_degrade_to_unsupported():
    segment = _seg("t:1-1")
    config = lv.LogicVerifierConfig(mode="warn")
    for payload in ([], ["APPROVE", "DISAPPROVE"], object(), [None]):
        provider = _BadProvider(payload)
        res = lv.verify_test_segments(
            "t", [segment], {}, provider=provider, config=config)
        assert res["action"] == "none" and res["warnings"] == []
        assert res["scores"][0]["status"] == lv.STATUS_UNSUPPORTED
        assert res["scores"][0]["label"] == "UNSUPPORTED"
        assert res["scores"][0]["labels"] is None


def test_default_and_fake_paths_make_no_network_calls(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    tests = [{"name": "t", "code": "def test_t():\n    assert 1 == 1\n"}]
    config = lv.LogicVerifierConfig(mode="warn")
    provider = lvp.FakeVerifierProvider({"t:2-2": "APPROVE"})
    out = lv.verify_tests_public(tests, provider=provider, config=config)
    assert out["ok"] is True and len(out["results"]) == 1

    off = lv.verify_tests_public(
        tests, provider=provider, config=lv.LogicVerifierConfig())
    assert off["enabled"] is False and off["results"] == []

    prompted = lvp.PromptedVerifierProvider(
        lambda messages, max_tokens=None: "APPROVE")
    out2 = lv.verify_tests_public(tests, provider=prompted, config=config)
    assert out2["ok"] is True
    assert out2["results"][0]["scores"][0]["status"] == lv.STATUS_LABEL_ONLY


def test_overflow_safe_numeric_and_provider_extremes(monkeypatch):
    huge = 10 ** 400
    assert lv.finite_float(huge) is None
    assert lv.finite_float(-huge) is None
    assert lv.validate_probabilities(
        _probs(huge, huge, huge)) is False
    assert lv.normalize_probabilities(_probs(huge, 1, 1)) is None
    big = lv.normalize_probabilities(_probs(1e308, 1e308, 1e308))
    assert big == pytest.approx(_probs(1 / 3, 1 / 3, 1 / 3))
    assert lv.compute_entropy(_probs(1e308, 1e308, 0.0)) == pytest.approx(1.0)
    assert lv.compute_margin(_probs(1e308, 1e308, 0.0)) == pytest.approx(0.0)

    invalid = lvp.parse_provider_output({"probabilities": _probs(huge, 1, 1)})
    assert invalid.status == lv.STATUS_UNSUPPORTED and invalid.labels is None
    scaled = lvp.parse_provider_output(
        {"probabilities": _probs(1e308, 1e308, 0.0)})
    assert scaled.status == lv.STATUS_SCORED
    assert scaled.labels == pytest.approx(_probs(0.5, 0.5, 0.0))
    huge_log = lvp.parse_provider_output(
        {"logprobs": {"APPROVE": -huge, "DISAPPROVE": -1,
                      "UNSUPPORTED": -2}})
    assert huge_log.status == lv.STATUS_UNSUPPORTED

    segment = _seg("t:1-1")
    config = lv.LogicVerifierConfig(mode="warn")
    provider = lvp.FakeVerifierProvider(
        lambda seg, ctx: {"probabilities": _probs(huge, huge, 0),
                          "tokens": huge})
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=provider, config=config)
    assert res["scores"][0]["status"] == lv.STATUS_UNSUPPORTED
    assert res["scores"][0]["labels"] is None and res["action"] == "none"

    def overflow_coerce(*args, **kwargs):
        raise OverflowError("coercion overflow")

    monkeypatch.setattr(lv, "_coerce_provider_scores", overflow_coerce)
    coerced = lv.verify_test_segments(
        "t", [segment], {}, provider=lvp.FakeVerifierProvider({"t:1-1": "APPROVE"}),
        config=config)
    assert coerced["scores"][0]["status"] == lv.STATUS_ERROR
    assert coerced["action"] == "none"

    def overflow_aggregate(*args, **kwargs):
        raise OverflowError("aggregation overflow")

    monkeypatch.setattr(lv, "aggregate_scores", overflow_aggregate)
    provider = lvp.FakeVerifierProvider({"t:1-1": "APPROVE"})
    aggregated = lv.verify_test_segments(
        "t", [segment], {}, provider=provider, config=config)
    assert aggregated["aggregation"]["numeric_count"] == 0
    assert "aggregation_error" in aggregated["notes"]


def test_provider_score_records_are_strictly_sanitized():
    segment = _seg("t:1-1")
    config = lv.LogicVerifierConfig(mode="warn")
    forged = lv.VerifierScore(
        segment_id="other:9-9", kind="bogus", label="APPROVE",
        labels=_probs(0.1, 0.8, 0.1), entropy=0.0, margin=0.0,
        scorer="forged", model_id="forged-model", status=lv.STATUS_SCORED,
        budget_used="not-a-mapping")  # type: ignore[arg-type]
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=_BadProvider([forged]), config=config)
    record = res["scores"][0]
    assert record["segment_id"] == "t:1-1" and record["kind"] == "assertion"
    assert record["label"] == "DISAPPROVE"
    assert record["labels"] == pytest.approx(_probs(0.1, 0.8, 0.1))
    assert record["entropy"] == pytest.approx(0.921928, abs=1e-5)
    assert record["margin"] == pytest.approx(0.7)
    assert record["scorer"] == "bad:v1"
    assert record["model_id"] == "bad-model"
    assert record["status"] == lv.STATUS_SCORED
    assert record["calibrated"] is True
    assert isinstance(record["budget_used"], dict)

    bad = lv.VerifierScore(
        segment_id="other:9-9", kind="bogus", label="APPROVE",
        labels=_probs(2.0, -1.0, 0.0), entropy=99.0, margin=99.0,
        status=lv.STATUS_SCORED, budget_used={"tokens": "bad"})  # type: ignore[arg-type]
    res_bad = lv.verify_test_segments(
        "t", [segment], {}, provider=_BadProvider([bad]), config=config)
    rec_bad = res_bad["scores"][0]
    assert rec_bad["status"] == lv.STATUS_UNSUPPORTED
    assert rec_bad["label"] == "UNSUPPORTED" and rec_bad["labels"] is None
    assert rec_bad["entropy"] is None and rec_bad["margin"] is None
    assert rec_bad["calibrated"] is False
    assert rec_bad["segment_id"] == "t:1-1"
    assert rec_bad["kind"] == "assertion"

    label_only = lv.VerifierScore(
        segment_id="other:9-9", status=lv.STATUS_LABEL_ONLY,
        label="APPROVE because", labels=_probs(0.1, 0.8, 0.1),
        budget_used=["segments", 1])  # type: ignore[arg-type]
    res_lo = lv.verify_test_segments(
        "t", [segment], {}, provider=_BadProvider([label_only]), config=config)
    rec_lo = res_lo["scores"][0]
    assert rec_lo["status"] == lv.STATUS_UNSUPPORTED
    assert rec_lo["labels"] is None and rec_lo["calibrated"] is False

    unknown = lv.VerifierScore(
        segment_id="x", status="mystery", label="APPROVE",
        budget_used={"tokens": 1})
    res_unknown = lv.verify_test_segments(
        "t", [segment], {}, provider=_BadProvider([unknown]), config=config)
    assert res_unknown["scores"][0]["status"] == lv.STATUS_UNSUPPORTED

    from_dict = lv.VerifierScore.from_dict({
        "segment_id": "x", "kind": "bogus", "label": "APPROVE",
        "labels": _probs(0.1, 0.8, 0.1), "entropy": 0.0, "margin": 0.0,
        "status": "scored", "budget_used": "bad"})
    assert from_dict.label == "DISAPPROVE"
    assert from_dict.entropy == pytest.approx(0.921928, abs=1e-5)
    assert from_dict.margin == pytest.approx(0.7)
    assert from_dict.kind == "reasoning_step"
    assert from_dict.budget_used == {}
    invalid_labels = lv.VerifierScore.from_dict({
        "segment_id": "x", "label": "APPROVE",
        "labels": _probs(2.0, -1.0, 0.0), "status": "scored",
        "budget_used": ["bad"]})
    assert invalid_labels.status == lv.STATUS_UNSUPPORTED
    assert invalid_labels.labels is None
    assert invalid_labels.entropy is None and invalid_labels.margin is None
    bad_lo = lv.VerifierScore.from_dict({
        "status": "label_only", "label": "MAYBE",
        "labels": _probs(0.1, 0.8, 0.1), "budget_used": None})
    assert bad_lo.status == lv.STATUS_UNSUPPORTED
    assert bad_lo.labels is None and bad_lo.calibrated is False

    fake = lvp.FakeVerifierProvider({"t:1-1": forged})
    direct = fake.score_segments([segment], {})[0]
    assert direct.segment_id == "t:1-1" and direct.kind == "assertion"
    assert direct.label == "DISAPPROVE"
    assert direct.scorer == lvp.FakeVerifierProvider().scorer
    assert isinstance(direct.budget_used, dict)


def test_config_clamps_and_failed_attempts_charge_budget():
    cfg = lv.LogicVerifierConfig(
        mode="warn", max_segments=10 ** 9, max_retries=10 ** 9,
        max_tokens_per_segment=10 ** 9, max_total_tokens=10 ** 12,
        timeout_s=10 ** 12, max_segment_chars=10 ** 9,
        context_chars=10 ** 9, top_k=10 ** 9, cache_max_entries=10 ** 9)
    assert cfg.max_segments == lv.MAX_SEGMENTS
    assert cfg.max_retries == lv.MAX_RETRIES
    assert cfg.max_tokens_per_segment == lv.MAX_TOKENS_PER_SEGMENT
    assert cfg.max_total_tokens == lv.MAX_TOTAL_TOKENS
    assert cfg.timeout_s == pytest.approx(lv.MAX_TIMEOUT_S)
    assert cfg.max_segment_chars == lv.MAX_SEGMENT_CHARS
    assert cfg.context_chars == lv.MAX_CONTEXT_CHARS
    assert cfg.top_k == lv.MAX_TOP_K
    assert cfg.cache_max_entries == lv.MAX_CACHE_ENTRIES

    env_cfg = lv.config_from_env({
        "HARNESS_LOGIC_VERIFIER_MODE": "warn",
        "HARNESS_LOGIC_VERIFIER_MAX_SEGMENTS": "999999",
        "HARNESS_LOGIC_VERIFIER_MAX_RETRIES": "999999",
        "HARNESS_LOGIC_VERIFIER_MAX_TOKENS_PER_SEGMENT": "999999",
        "HARNESS_LOGIC_VERIFIER_MAX_TOTAL_TOKENS": "999999999",
        "HARNESS_LOGIC_VERIFIER_TIMEOUT_S": "1e9",
        "HARNESS_LOGIC_VERIFIER_TOP_K": "999999",
        "HARNESS_LOGIC_VERIFIER_CACHE_MAX_ENTRIES": "999999",
    })
    assert env_cfg.max_segments == lv.MAX_SEGMENTS
    assert env_cfg.max_retries == lv.MAX_RETRIES
    assert env_cfg.max_tokens_per_segment == lv.MAX_TOKENS_PER_SEGMENT
    assert env_cfg.max_total_tokens == lv.MAX_TOTAL_TOKENS
    assert env_cfg.timeout_s == pytest.approx(lv.MAX_TIMEOUT_S)
    assert env_cfg.top_k == lv.MAX_TOP_K
    assert env_cfg.cache_max_entries == lv.MAX_CACHE_ENTRIES

    segment = _seg("t:1-1")
    always_error = lvp.FakeVerifierProvider(
        lambda seg, ctx: RuntimeError("down"))
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=always_error,
        config=lv.LogicVerifierConfig(mode="warn", max_retries=10 ** 9))
    assert always_error.call_count == lv.MAX_RETRIES + 1
    assert res["budget_used"]["provider_calls"] == lv.MAX_RETRIES + 1
    assert res["scores"][0]["budget_used"]["tokens"] > 0
    assert res["budget_used"]["tokens"] > 0

    segments = [_seg(f"t:{i}-{i}", "assert value == 12345")
                for i in range(1, 4)]
    failing = lvp.FakeVerifierProvider(
        lambda seg, ctx: TimeoutError("slow"))
    token_res = lv.verify_test_segments(
        "t", segments, {}, provider=failing,
        config=lv.LogicVerifierConfig(
            mode="warn", max_retries=lv.MAX_RETRIES, max_total_tokens=10))
    assert failing.call_count <= lv.MAX_RETRIES + 1
    assert token_res["budget_used"]["tokens"] >= 10
    assert any(item["reason"] == "token_budget"
               for item in token_res["skipped"])
    assert token_res["scores"][0]["status"] == lv.STATUS_TIMEOUT

    def prompt_error(messages, max_tokens=None):
        raise RuntimeError("down")

    prompt_score = lvp.PromptedVerifierProvider(
        prompt_error).score_segments([segment], {})[0]
    assert prompt_score.status == lv.STATUS_ERROR
    assert prompt_score.budget_used["tokens"] > 0


def test_direct_probability_maps_reject_negative_values():
    cases = (
        _probs(-0.1, -0.2, -0.3),
        _probs(0.5, -0.1, 0.6),
        {"APPROVE": -1, "DISAPPROVE": -2, "UNSUPPORTED": -3},
    )
    for raw in cases:
        parsed = lvp.parse_provider_output(raw)
        assert parsed.status == lv.STATUS_UNSUPPORTED
        assert parsed.labels is None
        score = lvp.score_from_raw(_seg(), raw, scorer="x")
        assert score.status == lv.STATUS_UNSUPPORTED
        assert score.labels is None
    logged = lvp.parse_provider_output({"logprobs": {
        "APPROVE": math.log(0.2), "DISAPPROVE": math.log(0.7),
        "UNSUPPORTED": math.log(0.1)}})
    assert logged.status == lv.STATUS_SCORED
    assert logged.labels == pytest.approx(_probs(0.2, 0.7, 0.1))


def test_parse_depth_cap_and_malformed_structures_do_not_recurse_unbounded():
    nested = "APPROVE"
    for _ in range(12):
        nested = json.dumps({"text": nested})
    result = lvp.parse_provider_output(nested)
    assert result.status == lv.STATUS_UNSUPPORTED
    assert result.labels is None

    deep_json = "[" * 5000 + "]" * 5000
    deep_res = lvp.parse_provider_output(deep_json)
    assert deep_res.status == lv.STATUS_UNSUPPORTED
    assert deep_res.labels is None

    huge_int_json = '{"label": ' + "9" * 5000 + "}"
    huge_res = lvp.parse_provider_output(huge_int_json)
    assert huge_res.status == lv.STATUS_UNSUPPORTED
    assert huge_res.labels is None

    malformed_code = "def test_t():\n    x = 1\x00\n"
    assert lvp.segments_from_test(
        {"name": "t", "code": malformed_code}) == []
    deep_code = "x = " + "(" * 5000 + "1" + ")" * 5000
    assert lvp.segments_from_test({"name": "t", "code": deep_code}) == []


def test_calibrated_requires_scored_status_and_valid_labels():
    segment = _seg()
    good = lv.make_scored_score(
        segment, _probs(0.1, 0.8, 0.1), scorer="s")
    assert good.calibrated is True
    mismatch = lv.VerifierScore(
        segment_id="t:1-1", status=lv.STATUS_SCORED, label="DISAPPROVE",
        labels=_probs(1.0, 0.0, 0.0))
    assert mismatch.calibrated is False
    invalid = lv.VerifierScore(
        segment_id="t:1-1", status=lv.STATUS_SCORED, label="DISAPPROVE",
        labels={"approve": -0.1, "disapprove": 0.8, "unsupported": 0.3})
    assert invalid.calibrated is False
    label_only = lv.VerifierScore(
        segment_id="t:1-1", status=lv.STATUS_LABEL_ONLY, label="DISAPPROVE",
        labels=_probs(0.1, 0.8, 0.1))
    assert label_only.calibrated is False


def test_public_validator_optional_verifier_hook_default_off_and_modes():
    from harness.invariant.support import public_validator as pv

    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "value"},
        "returns": "int", "raises": [], "behavior": [],
    }]}
    tests = [{"name": "test_t", "code": (
        "from pkg.mod import f\n"
        "def test_t():\n"
        "    assert f(1) == 1\n")}]
    provider = lvp.FakeVerifierProvider({
        "test_t:3-3": {"probabilities": _probs(0.05, 0.9, 0.05)}})

    off = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={})
    assert off["logic_verifier"]["enabled"] is False
    assert not any(x.get("rule", "").startswith("logic_verifier_")
                   for x in (off.get("warnings") or [])
                   + (off.get("blocking") or []))

    warn = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={},
        verifier_provider=provider,
        verifier_config=lv.LogicVerifierConfig(mode="warn"))
    assert warn["logic_verifier"]["enabled"] is True
    assert any(x.get("rule") == "logic_verifier_warn"
               for x in warn["warnings"])
    assert not any(x.get("rule") == "logic_verifier_block"
                   for x in warn["blocking"])

    blocked = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={},
        verifier_provider=provider,
        verifier_config=lv.LogicVerifierConfig(
            mode="block", block_threshold=0.5,
            calibration_validated=True))
    assert any(x.get("rule") == "logic_verifier_block"
               for x in blocked["blocking"])


def test_memory_and_recursion_errors_fail_open_for_fake_and_prompted():
    segment = _seg("t:1-1")
    block_cfg = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=0.5)
    cases = [
        MemoryError("out of memory"),
        RecursionError("too deep"),
        RuntimeError("down"),
        ValueError("bad"),
        KeyError("missing"),
        ArithmeticError("math"),
    ]
    for exc in cases:
        for payload in (exc, type(exc)):
            provider = lvp.FakeVerifierProvider(
                {segment["segment_id"]: payload})
            res = lv.verify_test_segments(
                "t", [segment], {}, provider=provider, config=block_cfg)
            assert res["mode"] == "block"
            assert res["blocking"] == [] and res["action"] == "none"
            record = res["scores"][0]
            assert record["status"] == lv.STATUS_ERROR
            assert record["label"] == "UNSUPPORTED"
            assert record["labels"] is None and record["calibrated"] is False

    for exc in (MemoryError("oom"), RecursionError("deep")):
        def failing(messages, max_tokens=None, _exc=exc):
            raise _exc

        score = lvp.PromptedVerifierProvider(
            failing).score_segments([segment], {})[0]
        assert score.status == lv.STATUS_ERROR
        assert score.label == "UNSUPPORTED" and score.labels is None


def test_cache_key_includes_provider_identity_and_isolates_instances():
    segment = _seg("t:1-1")
    base = dict(
        scorer="same:v1", model_id="same-model", prompt_version="v1",
        prompt_text="prompt", segment_id="t:1-1",
        segment_text="assert value == 2")
    assert lv.cache_key(**base, provider_identity="p1") != lv.cache_key(
        **base, provider_identity="p2")
    assert lv.cache_key(**base, provider_identity="p1") == lv.cache_key(
        **base, provider_identity="p1")

    cache = lv.VerifierCache()
    config = lv.LogicVerifierConfig(mode="warn")
    first_high = lvp.FakeVerifierProvider(
        {"t:1-1": {"probabilities": _probs(0.1, 0.8, 0.1)}},
        model_id="same-model", version="v1")
    first_res = lv.verify_test_segments(
        "t", [segment], {}, provider=first_high, config=config, cache=cache)
    assert first_res["scores"][0]["label"] == "DISAPPROVE"
    second_low = lvp.FakeVerifierProvider(
        {"t:1-1": {"probabilities": _probs(0.8, 0.1, 0.1)}},
        model_id="same-model", version="v1")
    second_res = lv.verify_test_segments(
        "t", [segment], {}, provider=second_low, config=config, cache=cache)
    assert second_low.call_count == 1
    assert second_res["scores"][0]["cache_hit"] is False
    assert second_res["scores"][0]["label"] == "APPROVE"

    namespace = "shared-fake-namespace"
    shared_first = lvp.FakeVerifierProvider(
        {"t:1-1": "APPROVE"}, model_id="same-model", version="v1",
        cache_namespace=namespace)
    shared_second = lvp.FakeVerifierProvider(
        lambda seg, ctx: (_ for _ in ()).throw(
            AssertionError("namespace hit should avoid provider call")),
        model_id="same-model", version="v1",
        cache_namespace=namespace)
    lv.verify_test_segments(
        "t", [segment], {}, provider=shared_first, config=config, cache=cache)
    shared_res = lv.verify_test_segments(
        "t", [segment], {}, provider=shared_second, config=config, cache=cache)
    assert shared_second.call_count == 0
    assert shared_res["scores"][0]["cache_hit"] is True
    assert shared_res["scores"][0]["label"] == "APPROVE"

    calls = {"a": 0}

    def chat_a(messages, max_tokens=None):
        calls["a"] += 1
        return "APPROVE"

    prompted_cache = lv.VerifierCache()
    prompted_a = lvp.PromptedVerifierProvider(
        chat_a, model_id="same-model", version="v1")
    prompted_b = lvp.PromptedVerifierProvider(
        chat_a, model_id="same-model", version="v1")
    prompted_c = lvp.PromptedVerifierProvider(
        lambda messages, max_tokens=None: "DISAPPROVE",
        model_id="same-model", version="v1")
    lv.verify_test_segments(
        "t", [segment], {}, provider=prompted_a, config=config,
        cache=prompted_cache)
    hit = lv.verify_test_segments(
        "t", [segment], {}, provider=prompted_b, config=config,
        cache=prompted_cache)
    assert calls["a"] == 1 and hit["scores"][0]["cache_hit"] is True
    miss = lv.verify_test_segments(
        "t", [segment], {}, provider=prompted_c, config=config,
        cache=prompted_cache)
    assert miss["scores"][0]["cache_hit"] is False
    assert miss["scores"][0]["label"] == "DISAPPROVE"


def test_zero_block_threshold_downgrades_and_never_blocks_approve():
    cfg = lv.LogicVerifierConfig(
        mode="block", calibration_validated=True, block_threshold=0.0,
        warn_threshold=0.5, escalate_threshold=0.7)
    mode, notes = lv.effective_mode(cfg)
    assert mode == "escalate" and notes == ["block_threshold_invalid"]

    segment = _seg("t:1-1")
    approve = lvp.FakeVerifierProvider(
        {"t:1-1": {"probabilities": _probs(1.0, 0.0, 0.0)}})
    res = lv.verify_test_segments(
        "t", [segment], {}, provider=approve, config=cfg)
    assert res["mode"] == "escalate" and res["action"] == "none"
    assert res["blocking"] == [] and res["warnings"] == []

    high = lvp.FakeVerifierProvider(
        {"t:1-1": {"probabilities": _probs(0.1, 0.8, 0.1)}})
    res_high = lv.verify_test_segments(
        "t", [segment], {}, provider=high, config=cfg)
    assert res_high["mode"] == "escalate"
    assert res_high["action"] == "escalate"
    assert res_high["blocking"] == [] and res_high["escalations"]

    agg = lv.aggregate_scores(
        [lv.make_scored_score(
            segment, _probs(1.0, 0.0, 0.0), scorer="s").to_dict()],
        block_threshold=0.0)
    assert agg["block_flags"] == []


def test_score_from_raw_clamps_huge_provider_token_counts():
    segment = _seg("t:1-1")
    huge = 10 ** 20
    score = lvp.score_from_raw(
        segment, {"label": "APPROVE", "tokens": huge}, scorer="s")
    assert 0 <= score.budget_used["tokens"] <= lv.MAX_TOKENS_PER_SEGMENT
    assert score.budget_used["tokens"] == lv.MAX_TOKENS_PER_SEGMENT

    defaulted = lvp.score_from_raw(
        segment, "APPROVE", scorer="s", default_tokens=huge)
    assert defaulted.budget_used["tokens"] == lv.MAX_TOKENS_PER_SEGMENT

    nested = lvp.score_from_raw(
        segment, {"label": "APPROVE", "usage": {"total_tokens": huge}},
        scorer="s")
    assert nested.budget_used["tokens"] <= lv.MAX_TOKENS_PER_SEGMENT

    provider = lvp.FakeVerifierProvider(
        lambda seg, ctx: {"probabilities": _probs(0.1, 0.2, 0.7),
                          "tokens": huge})
    cfg = lv.LogicVerifierConfig(mode="warn")
    res = lv.verify_test_segments(
        "t", [_seg("t:1-1"), _seg("t:2-2")], {}, provider=provider,
        config=cfg)
    assert len(res["scores"]) == 2 and res["skipped"] == []
    assert res["budget_used"]["tokens"] <= (
        2 * cfg.max_tokens_per_segment)
    assert all(item["budget_used"]["tokens"] <= cfg.max_tokens_per_segment
               for item in res["scores"])


def test_token_records_reject_mixed_or_malformed_probability_payloads():
    log = math.log
    mixed = {"token_probabilities": [
        {"token": "APPROVE", "probability": 0.2},
        {"token": "DISAPPROVE", "logprob": log(0.7)},
        {"token": "UNSUPPORTED", "probability": 0.1},
    ]}
    prob_under_log = {"logprobs": [
        {"token": "APPROVE", "probability": 0.2},
        {"token": "DISAPPROVE", "probability": 0.7},
        {"token": "UNSUPPORTED", "probability": 0.1},
    ]}
    both_fields = {"logprobs": [
        {"token": "APPROVE", "probability": 0.2, "logprob": log(0.2)},
        {"token": "DISAPPROVE", "logprob": log(0.7)},
        {"token": "UNSUPPORTED", "logprob": log(0.1)},
    ]}
    missing_scale = {"token_probabilities": [
        {"token": "APPROVE"},
        {"token": "DISAPPROVE", "probability": 0.7},
        {"token": "UNSUPPORTED", "probability": 0.1},
    ]}
    for raw in (mixed, prob_under_log, both_fields, missing_scale):
        parsed = lvp.parse_provider_output(raw)
        assert parsed.status == lv.STATUS_UNSUPPORTED
        assert parsed.labels is None
        score = lvp.score_from_raw(_seg(), raw, scorer="x")
        assert score.status == lv.STATUS_UNSUPPORTED and score.labels is None

    both_containers = {
        "probabilities": _probs(0.2, 0.7, 0.1),
        "logprobs": {"APPROVE": log(0.2), "DISAPPROVE": log(0.7),
                     "UNSUPPORTED": log(0.1)},
    }
    parsed_both = lvp.parse_provider_output(both_containers)
    assert parsed_both.status == lv.STATUS_UNSUPPORTED
    assert parsed_both.labels is None

    valid_probs = {"token_probabilities": [
        {"token": "APPROVE", "probability": 0.2},
        {"token": "DISAPPROVE", "probability": 0.7},
        {"token": "UNSUPPORTED", "probability": 0.1},
    ]}
    valid = lvp.parse_provider_output(valid_probs)
    assert valid.status == lv.STATUS_SCORED
    assert valid.labels == pytest.approx(_probs(0.2, 0.7, 0.1))


def test_public_validator_uses_env_verifier_config_only_with_provider(
        monkeypatch):
    from harness.invariant.support import public_validator as pv

    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "value"},
        "returns": "int", "raises": [], "behavior": [],
    }]}
    tests = [{"name": "test_t", "code": (
        "from pkg.mod import f\n"
        "def test_t():\n"
        "    assert f(1) == 1\n")}]
    provider = lvp.FakeVerifierProvider({
        "test_t:3-3": {"probabilities": _probs(0.05, 0.9, 0.05)}})
    monkeypatch.delenv("HARNESS_LOGIC_VERIFIER_MODE", raising=False)

    env_off = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={},
        verifier_provider=provider)
    assert env_off["logic_verifier"]["enabled"] is False
    assert provider.call_count == 0

    monkeypatch.setenv("HARNESS_LOGIC_VERIFIER_MODE", "warn")
    env_warn = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={},
        verifier_provider=provider)
    assert env_warn["logic_verifier"]["enabled"] is True
    assert env_warn["logic_verifier"]["mode"] == "warn"
    assert provider.call_count >= 1
    assert any(x.get("rule") == "logic_verifier_warn"
               for x in env_warn["warnings"])

    no_provider = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={})
    assert no_provider["logic_verifier"]["enabled"] is False
    assert not any(x.get("rule", "").startswith("logic_verifier_")
                   for x in (no_provider.get("warnings") or [])
                   + (no_provider.get("blocking") or []))
