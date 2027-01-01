"""CPU tests for protocol/fake conformance validation."""
from __future__ import annotations

from harness.invariant.support import contract_conformance as cc

CONTRACT = {
    "exports": [
        {
            "module": "tpkg.client", "symbol": "call", "kind": "function",
            "signature": "call(client, url)", "returns": "int",
            "parameters": {"client": "injected client protocol; no real network",
                           "url": "url"},
            "raises": [], "behavior": ["calls client.get(url)"],
            "testability": "inject fake client protocol",
        },
        {
            "module": "tpkg.client", "symbol": "client.get",
            "kind": "protocol", "signature": "get(url)",
            "parameters": {"url": "url"}, "returns": "response",
            "raises": [], "behavior": ["returns response"], "contract_refs": [],
        },
    ],
    "testability": ["inject fake client protocol"],
}
INVS = [{"id": "I1", "statement": "call uses client.get(url)",
         "target": "tpkg.client:call", "covers": ["call"]}]


def _check(code: str) -> dict:
    return cc.check_test_conformance(
        [{"name": "test_x", "kind": "positive", "code": code}],
        CONTRACT, INVS)


def test_accepts_local_fake_with_matching_protocol_method():
    code = (
        "from tpkg.client import call\n"
        "class FakeClient:\n"
        "    def get(self, url):\n"
        "        return 1\n"
        "def test_x():\n"
        "    c = FakeClient()\n"
        "    assert call(c, 'u') == 1\n"
    )
    res = _check(code)
    assert res["ok"] is True, res


def test_rejects_fake_missing_protocol_method():
    code = (
        "from tpkg.client import call\n"
        "class FakeClient:\n"
        "    def post(self, url):\n"
        "        return 1\n"
        "def test_x():\n"
        "    c = FakeClient()\n"
        "    assert call(c, 'u') == 1\n"
    )
    res = _check(code)
    assert res["ok"] is False
    assert any(x["rule"] == "protocol_fake_missing_method"
               for x in res["blocking"])


def test_rejects_fake_protocol_signature_mismatch():
    code = (
        "from tpkg.client import call\n"
        "class FakeClient:\n"
        "    def get(self):\n"
        "        return 1\n"
        "def test_x():\n"
        "    c = FakeClient()\n"
        "    assert call(c, 'u') == 1\n"
    )
    res = _check(code)
    assert res["ok"] is False
    assert any(x["rule"] == "protocol_fake_signature_mismatch"
               for x in res["blocking"])


def test_callback_parameter_is_not_assigned_single_client_protocol():
    contract = {
        "exports": [
            {
                "module": "tpkg.client", "symbol": "run", "kind": "function",
                "signature": "run(client, *, sleep=lambda s: None)",
                "returns": "int",
                "parameters": {
                    "client": "injected client implementing get(url)",
                    "sleep": "injected sleep callback called with seconds",
                },
                "raises": [], "behavior": ["calls client.get(url)"],
            },
            {
                "module": "tpkg.client", "symbol": "client.get",
                "kind": "protocol", "signature": "get(url)",
                "parameters": {"url": "url"}, "returns": "response",
                "raises": [], "behavior": ["returns response"],
            },
        ],
        "testability": ["inject fake client protocol"],
    }
    code = (
        "from tpkg.client import run\n"
        "class FakeClient:\n"
        "    def get(self, url):\n"
        "        return 1\n"
        "class FakeSleep:\n"
        "    def __call__(self, seconds):\n"
        "        pass\n"
        "def test_x():\n"
        "    c = FakeClient()\n"
        "    s = FakeSleep()\n"
        "    assert run(c, sleep=s) == 1\n"
    )
    res = cc.check_test_conformance(
        [{"name": "test_x", "kind": "positive", "code": code}],
        contract, [{"id": "I1", "statement": "run uses client.get",
                    "target": "tpkg.client:run", "covers": ["run"]}])
    assert not any(x["rule"] == "protocol_fake_missing_method"
                   for x in res["blocking"]), res
