"""Model-generation failure modes at the OpenCode proxy boundary.

The proxy is the transport path where OpenCode receives model-generated
responses.  A failed/malformed backend reply must never be masked as a normal
successful model completion or crash the proxy for subsequent requests.
"""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import opencode_model as om  # noqa: E402


class _BackendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n > 0 else b""
        self.server.requests.append((self.path, raw))
        beh = self.server.behavior
        if beh.get("close_without_response"):
            self.close_connection = True
            return
        if beh.get("stream"):
            chunks = beh.get("chunks") or []
            try:
                self.send_response(int(beh.get("status", 200)))
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    time.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        body = beh.get("body", b"{}")
        if beh.get("truncate"):
            # Advertise more bytes than we actually write so the proxy's
            # http.client response read raises IncompleteRead.
            try:
                self.send_response(int(beh.get("status", 200)))
                self.send_header("Content-Type", beh.get("content_type", "application/json"))
                self.send_header("Content-Length", str(len(body) + 64))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        try:
            self.send_response(int(beh.get("status", 200)))
            self.send_header("Content-Type", beh.get("content_type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _start_backend(behavior: dict):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _BackendHandler)
    srv.daemon_threads = True
    srv.behavior = behavior
    srv.requests = []
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True)
    t.start()
    return srv, srv.server_address[1]


@pytest.fixture
def proxy_env(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "OUT_DIR", tmp_path)
    monkeypatch.setattr(om, "SLOT_DIR", tmp_path / "slots")
    monkeypatch.setattr(om, "PROXY_LOG", tmp_path / "proxy.log")
    monkeypatch.setattr(om, "KV_CACHE_INDEX", tmp_path / "kv_cache_index.json")

    def make(behavior: dict | None = None, *, backend_port: int | None = None,
             adaptive: bool = False):
        backend = None
        if backend_port is None:
            backend, backend_port = _start_backend(behavior or {})
        httpd = om.start_proxy(
            "127.0.0.1", 0, backend_port,
            normal_depth=0, tool_depth=0, alias="test-model",
            adaptive=adaptive, n_slots=2)
        return backend, httpd, backend_port, httpd.server_address[1]

    started = []

    def factory(behavior=None, *, backend_port=None, adaptive=False):
        backend, httpd, bport, pport = make(behavior, backend_port=backend_port,
                                            adaptive=adaptive)
        started.append((backend, httpd))
        return backend, httpd, bport, pport

    yield factory
    for backend, httpd in started:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
        if backend is not None:
            try:
                backend.shutdown()
                backend.server_close()
            except Exception:
                pass


def _post(port: int, body: bytes, path: str = "/v1/chat/completions"):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
    try:
        conn.request("POST", path, body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def _chat_body(stream: bool = False, *, system: bool | str = False) -> bytes:
    messages = []
    if system:
        content = system if isinstance(system, str) else "You are a test assistant."
        messages.append({"role": "system", "content": content})
    messages.append({"role": "user", "content": "hello"})
    obj = {"model": "test-model", "messages": messages,
           "stream": bool(stream)}
    return json.dumps(obj).encode("utf-8")


def test_proxy_backend_unavailable_returns_502(proxy_env):
    # Reserve a port then release it so the backend connection is refused.
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()
    _, _, _, pport = proxy_env(backend_port=dead_port)
    status, _, data = _post(pport, _chat_body())
    assert status == 502
    payload = json.loads(data.decode("utf-8"))
    assert "backend unavailable" in payload["error"]["message"]


def test_proxy_backend_500_is_forwarded_not_masked(proxy_env):
    backend, _, _, pport = proxy_env({
        "status": 500,
        "body": b'{"error":{"message":"model generation failed"}}',
    })
    status, _, data = _post(pport, _chat_body())
    assert status == 500
    assert b"model generation failed" in data
    assert backend.requests, "backend did not receive the request"


def test_proxy_backend_closes_without_response_returns_502(proxy_env):
    backend, _, _, pport = proxy_env({"close_without_response": True})
    status, _, data = _post(pport, _chat_body())
    assert status == 502
    assert b"backend unavailable" in data
    assert backend.requests


def test_proxy_malformed_json_body_is_forwarded_safely(proxy_env):
    backend, _, _, pport = proxy_env({"status": 200, "body": b"not-json"})
    status, _, data = _post(pport, _chat_body())
    assert status == 200
    assert data == b"not-json"
    # A malformed model body must not poison the proxy: a second request works.
    status2, _, data2 = _post(pport, _chat_body())
    assert status2 == 200 and data2 == b"not-json"
    assert len(backend.requests) >= 2


def test_proxy_truncated_backend_body_returns_502_and_stays_alive(proxy_env):
    backend, _, _, pport = proxy_env({
        "status": 200,
        "truncate": True,
        "body": b'{"choices":[{"message":{"content":"partial"}}]}',
    })
    status, _, data = _post(pport, _chat_body(system=True))
    assert status == 502
    assert b"backend read error" in data
    # The backend now serves a complete reply; the proxy must still be alive.
    backend.behavior.clear()
    backend.behavior.update({"status": 200, "body": b'{"ok":true}'})
    status2, _, data2 = _post(pport, _chat_body())
    assert status2 == 200 and data2 == b'{"ok":true}'


def test_proxy_valid_timings_with_system_prompt_recorded(proxy_env):
    body = json.dumps({
        "choices": [{"message": {"content": "hi"}}],
        "timings": {"predicted_per_second": 42.5, "draft_n": 8,
                    "draft_n_accepted": 4},
    }).encode("utf-8")
    backend, httpd, _, pport = proxy_env({"status": 200, "body": body},
                                         adaptive=True)
    status, _, data = _post(pport, _chat_body(system=True))
    assert status == 200 and data == body
    deadline = time.time() + 2
    while time.time() < deadline:
        snap = httpd.adaptive.snapshot()
        if snap["normal"]["depths"]["1"]["n"] >= 1:
            break
        time.sleep(0.01)
    snap = httpd.adaptive.snapshot()
    assert snap["normal"]["depths"]["1"] == {
        "n": 1, "ewma_tps": 42.5, "last_acc": 0.5}
    assert backend.requests
    status2, _, data2 = _post(pport, _chat_body(system=True))
    assert status2 == 200 and data2 == body


@pytest.mark.parametrize("timings", [
    [1],
    "fast",
    {"predicted_per_second": "fast", "draft_n": "many",
     "draft_n_accepted": "some"},
    {"predicted_per_second": 12.5, "draft_n": None,
     "draft_n_accepted": [1]},
])
def test_proxy_malformed_timings_with_system_prompt_do_not_crash(proxy_env, timings):
    body = json.dumps({
        "choices": [{"message": {"content": "ok"}}],
        "timings": timings,
    }).encode("utf-8")
    backend, _, _, pport = proxy_env({"status": 200, "body": body})
    status, _, data = _post(pport, _chat_body(system=True))
    assert status == 200 and data == body
    # A post-response crash would skip the KV save hook that follows the
    # adaptive timing block; wait for it to prove the handler completed.
    deadline = time.time() + 2
    saw_save = False
    while time.time() < deadline:
        if any(str(path).startswith("/slots/") for path, _ in backend.requests):
            saw_save = True
            break
        time.sleep(0.01)
    assert saw_save, "post-response hook did not complete"
    status2, _, data2 = _post(pport, _chat_body(system=True))
    assert status2 == 200 and data2 == body


def test_proxy_malformed_request_body_passes_through_without_crash(proxy_env):
    backend, _, _, pport = proxy_env({"status": 200, "body": b'{"ok":true}'})
    status, _, data = _post(pport, b"{not valid json")
    assert status == 200
    assert data == b'{"ok":true}'
    assert backend.requests[0][1] == b"{not valid json"


def test_proxy_streaming_midstream_close_terminates_cleanly(proxy_env):
    backend, _, _, pport = proxy_env({
        "stream": True,
        "chunks": [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'],
    })
    status, headers, data = _post(pport, _chat_body(stream=True))
    assert status == 200
    assert b"hi" in data
    # Chunked response must be terminated (http.client strips the terminator;
    # the chunked header plus completed read confirms clean termination).
    assert any(k.lower() == "transfer-encoding" and "chunked" in v.lower()
               for k, v in headers.items())
    assert backend.requests
    # Proxy remains healthy after a stream that closes mid-generation.
    status2, _, data2 = _post(pport, _chat_body(stream=True))
    assert status2 == 200 and b"hi" in data2


def test_proxy_streaming_malformed_timing_chunks_do_not_crash(proxy_env):
    backend, _, _, pport = proxy_env({
        "stream": True,
        "chunks": [
            b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n',
            b'data: {"timings": "bad"}\n\n',
            b'data: {"timings": {not json}}\n\n',
            b"data: [DONE]\n\n",
        ],
    })
    status, _, data = _post(pport, _chat_body(stream=True, system=True))
    assert status == 200
    assert b"x" in data and b'"timings"' in data and b"[DONE]" in data
    assert backend.requests
    # Still serves requests after malformed SSE timing metadata.
    status2, _, data2 = _post(pport, _chat_body(stream=True, system=True))
    assert status2 == 200 and b"x" in data2 and b"[DONE]" in data2


class _FakeWarmupResp:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_warmup_rejects_choice_missing_message_or_text(monkeypatch):
    def fake_urlopen(req, timeout=60):
        return _FakeWarmupResp({
            "timings": {"prompt_n": 4, "predicted_n": 2},
            "choices": [{}],
        })

    monkeypatch.setattr(om.urllib.request, "urlopen", fake_urlopen)
    res = om.warmup(1, timeout=1)
    assert res["ok"] is False
    assert "message content" in res["error"]


def test_warmup_accepts_valid_choice_content(monkeypatch):
    def fake_urlopen(req, timeout=60):
        return _FakeWarmupResp({
            "timings": {"prompt_n": 4, "predicted_n": 2},
            "choices": [{"message": {"content": "ok"}}],
        })

    monkeypatch.setattr(om.urllib.request, "urlopen", fake_urlopen)
    res = om.warmup(1, timeout=1)
    assert res["ok"] is True
    assert res["prompt_n"] == 4 and res["predicted_n"] == 2
