"""Checks the one piece of code that talks to Claude, using a stand-in for the API client."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from swarm.config import load_settings
from swarm.llm import LLM, LLMError, image_block, text_block
from swarm.models import Judgement, RefinedWindow


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Records every request and answers from a queue."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []
        self.messages = SimpleNamespace(stream=self._stream)

    def _stream(self, **request):
        self.requests.append(request)
        return FakeStream(self.answers.pop(0))


def message(text: str, stop_reason: str = "end_turn", thinking: bool = False):
    content = []
    if thinking:
        content.append(SimpleNamespace(type="thinking", thinking="..."))
    content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=SimpleNamespace(input_tokens=1200, output_tokens=80))


GOOD = '{"start": 1.5, "end": 6.5, "reason": "clean start"}'


def test_the_request_tells_claude_the_exact_shape_of_the_answer(tmp_path):
    picture = tmp_path / "frame.jpg"
    picture.write_bytes(b"\xff\xd8fake-jpeg")
    client = FakeClient([message(GOOD, thinking=True)])
    llm = LLM(load_settings(), client=client, log=lambda _line: None)

    answer = llm.ask("footage", "You are the footage agent.", [text_block("c01 at 1.00s"), image_block(picture)], RefinedWindow)

    assert answer == RefinedWindow(start=1.5, end=6.5, reason="clean start")
    request = client.requests[0]
    assert request["model"] == "claude-sonnet-5-5" and request["max_tokens"] == 16000
    assert request["system"] == "You are the footage agent."
    schema = request["output_config"]["format"]
    assert schema["type"] == "json_schema" and schema["schema"]["required"] == ["start", "end", "reason"]
    assert schema["schema"]["additionalProperties"] is False
    assert "temperature" not in request and "thinking" not in request
    image = request["messages"][0]["content"][1]
    assert image["source"]["media_type"] == "image/jpeg"
    assert base64.standard_b64decode(image["source"]["data"]) == b"\xff\xd8fake-jpeg"
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (1, 1200, 80)


def test_a_cut_off_answer_is_asked_again_with_more_room():
    client = FakeClient([message('{"start": 1.5, "en', stop_reason="max_tokens"), message(GOOD)])
    llm = LLM(load_settings(), client=client, log=lambda _line: None)
    assert llm.ask("footage", "s", "hello", RefinedWindow).end == 6.5
    assert [request["max_tokens"] for request in client.requests] == [16000, 32000]


def test_a_refusal_and_a_broken_answer_stop_with_a_plain_message():
    llm = LLM(load_settings(), client=FakeClient([message("", stop_reason="refusal")]), log=lambda _line: None)
    with pytest.raises(LLMError, match="declined"):
        llm.ask("script", "s", "hello", RefinedWindow)

    llm = LLM(load_settings(), client=FakeClient([message("not json"), message('{"start": "x"}')]), log=lambda _line: None)
    with pytest.raises(LLMError, match="did not get a usable answer"):
        llm.ask("script", "s", "hello", RefinedWindow)


def test_capital_letters_in_a_fixed_choice_are_accepted():
    # The API does not promise the capitalisation of fixed choices such as "block" / "fix" / "note".
    client = FakeClient([message('{"hook_score": 7, "sells_score": 6, "issues": [{"severity": "Block", "where": "hook", "problem": "p", "fix": "f"}], "verdict": "v"}')])
    llm = LLM(load_settings(), client=client, log=lambda _line: None)
    assert llm.ask("review", "s", "hello", Judgement).issues[0].severity == "block"


def test_a_per_agent_model_and_effort_from_settings_are_sent():
    settings = load_settings().model_copy(update={"models": {"review": "claude-opus-5-5"}, "effort": "low"})
    client = FakeClient([message(GOOD), message(GOOD)])
    llm = LLM(settings, client=client, log=lambda _line: None)
    llm.ask("review", "s", "hello", RefinedWindow)
    llm.ask("script", "s", "hello", RefinedWindow)
    assert [request["model"] for request in client.requests] == ["claude-opus-5-5", "claude-sonnet-5-5"]
    assert client.requests[0]["output_config"]["effort"] == "low"


def test_without_a_key_the_message_says_what_to_do(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        _ = LLM(load_settings(), log=lambda _line: None).client
