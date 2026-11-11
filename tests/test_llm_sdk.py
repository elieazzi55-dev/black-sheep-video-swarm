"""Drives the real anthropic SDK against a tiny local server that speaks the API's streaming format.

The other LLM tests use a stand-in client. This one proves the request the SDK
actually puts on the wire has the shape the API documents (model, system,
images, output_config.format) and that a streamed answer comes back parsed.
No internet and no API key are used.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

anthropic = pytest.importorskip("anthropic")

from swarm.config import load_settings  # noqa: E402
from swarm.llm import LLM, LLMError, image_block, text_block  # noqa: E402
from swarm.models import RefinedWindow  # noqa: E402


def sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


def stream_body(text: str, stop_reason: str = "end_turn") -> bytes:
    half = len(text) // 2
    return b"".join([
        sse("message_start", {"type": "message_start", "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 321, "output_tokens": 1},
        }}),
        sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[:half]}}),
        sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[half:]}}),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 45}}),
        sse("message_stop", {"type": "message_stop"}),
    ])


@pytest.fixture()
def api():
    """A local stand-in for api.anthropic.com. `api.answers` is the queue of replies."""
    seen: list[dict] = []
    answers: list[tuple[int, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the name http.server expects
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", "0"))) or b"{}")
            seen.append({"path": self.path, "headers": {key.lower(): value for key, value in self.headers.items()}, "body": body})
            status, payload = answers.pop(0)
            self.send_response(status)
            self.send_header("content-type", "text/event-stream" if status == 200 else "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.seen, server.answers = seen, answers
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    server.shutdown()
    server.server_close()


def client_for(api, monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    return anthropic.Anthropic(api_key="test-key", base_url=api.url, max_retries=0, timeout=20.0)


def test_the_real_sdk_sends_the_documented_request_and_parses_the_streamed_answer(api, tmp_path, monkeypatch):
    picture = tmp_path / "frame.jpg"
    picture.write_bytes(b"\xff\xd8fake-jpeg")
    api.answers.append((200, stream_body('{"start": 1.5, "end": 6.5, "reason": "clean start"}')))
    llm = LLM(load_settings(), client=client_for(api, monkeypatch), log=lambda _line: None)

    answer = llm.ask("footage", "You are the footage agent.", [text_block("c01 at 1.00s"), image_block(picture)], RefinedWindow)

    assert answer == RefinedWindow(start=1.5, end=6.5, reason="clean start")
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (1, 321, 45)

    request = api.seen[0]
    assert request["path"].startswith("/v1/messages")
    headers = request["headers"]
    assert "test-key" in headers.get("x-api-key", "") + headers.get("authorization", "")   # the SDK picks the header
    assert "anthropic-version" in headers
    body = request["body"]
    assert body["model"] == "claude-sonnet-5-5" and body["max_tokens"] == 16000 and body["stream"] is True
    assert body["system"] == "You are the footage agent."
    kinds = [block["type"] for block in body["messages"][0]["content"]]
    assert body["messages"][0]["role"] == "user" and kinds == ["text", "image"]
    assert body["messages"][0]["content"][1]["source"]["type"] == "base64"
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema" and set(fmt["schema"]["properties"]) == {"start", "end", "reason"}
    assert fmt["schema"]["additionalProperties"] is False
    # Nothing the current models reject or that this tool does not mean to send.
    assert not {"temperature", "top_p", "top_k", "thinking", "tools", "output_format"} & set(body)


def test_a_cut_off_stream_is_asked_again_through_the_real_sdk(api, monkeypatch):
    api.answers.append((200, stream_body('{"start": 1.5, "en', stop_reason="max_tokens")))
    api.answers.append((200, stream_body('{"start": 2.0, "end": 7.0, "reason": "second try"}')))
    llm = LLM(load_settings(), client=client_for(api, monkeypatch), log=lambda _line: None)
    assert llm.ask("footage", "s", "hello", RefinedWindow).start == 2.0
    assert [request["body"]["max_tokens"] for request in api.seen] == [16000, 32000]


@pytest.mark.parametrize("status, error_type, expected", [
    (401, "authentication_error", "rejected the API key"),
    (404, "not_found_error", "does not know the model"),
    (400, "invalid_request_error", r"returned an error \(400\)"),
])
def test_api_errors_become_plain_messages(api, monkeypatch, status, error_type, expected):
    payload = json.dumps({"type": "error", "error": {"type": error_type, "message": "nope"}}).encode("utf-8")
    api.answers.append((status, payload))
    llm = LLM(load_settings(), client=client_for(api, monkeypatch), log=lambda _line: None)
    with pytest.raises(LLMError, match=expected):
        llm.ask("script", "s", "hello", RefinedWindow)
