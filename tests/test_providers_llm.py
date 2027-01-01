import json
import signal
import subprocess
import sys

import httpx
import pytest
from pydantic import Field

from video_factory.config import Settings
from video_factory.errors import Cancelled, FactoryError, ModerationError, ProviderError
from video_factory.models import Model, Script
from video_factory.providers import http, llm, local


class Answer(Model):
    name: str = Field(max_length=5)
    count: int = Field(1, ge=1)


@pytest.fixture
def server(monkeypatch, tmp_path):
    def start(*replies):
        calls, queue = [], list(replies)

        def handle(request):
            calls.append(json.loads(request.content))
            return queue.pop(0)

        monkeypatch.setattr(http, "transport", httpx.MockTransport(handle))
        costs = []
        settings = Settings(data_dir=tmp_path, openrouter_api_key="or-key-1")

        def ask():
            return llm.complete_json(settings, "sys", "user", Answer, tick=lambda: None, on_cost=costs.append)

        return ask, calls, costs

    return start


def reply(content, reason="stop", **message):
    choice = {"index": 0, "finish_reason": reason, "message": {"role": "assistant", "content": content, **message}}
    return httpx.Response(200, json={"choices": [choice], "usage": {"cost": 0.01}})


def test_fenced_answer_and_cost(server):
    ask, calls, costs = server(reply('Here:\n```json\n{"name": "fox", "count": 2}\n```'))
    assert ask() == Answer(name="fox", count=2)
    assert costs == [0.01]
    sent = calls[0]["response_format"]["json_schema"]
    assert sent["strict"] is True and sent["schema"]["required"] == ["name", "count"]
    assert "max_tokens" not in calls[0]


def test_one_repair_round(server):
    ask, calls, costs = server(reply('{"name": "much too long"}'), reply('{"name": "ok"}'))
    assert ask().name == "ok"
    assert "name: String should have at most 5" in calls[1]["messages"][1]["content"] and len(costs) == 2
    ask, _, _ = server(reply("nonsense"), reply("nonsense"))
    with pytest.raises(ProviderError, match="twice"):
        ask()


def test_truncation_and_refusal(server):
    ask, calls, costs = server(reply('{"name": "a', "length"))
    with pytest.raises(ProviderError, match="cut off"):
        ask()
    assert len(calls) == 1 and costs == [0.01]
    ask, calls, _ = server(reply(None, refusal="I will not"))
    with pytest.raises(ModerationError, match="I will not"):
        ask()
    assert len(calls) == 1


def test_model_without_schema_support(server):
    ask, calls, _ = server(httpx.Response(400, json={"error": {"message": "Schema is too complex"}}), reply('{"name": "ok"}'))
    assert ask().name == "ok"
    assert "response_format" not in calls[1] and "JSON Schema" in calls[1]["messages"][0]["content"]


def test_portable_schema_of_a_script():
    schema = llm.portable_schema(Script.model_json_schema())
    text = json.dumps(schema)
    for word in ("maxLength", "exclusiveMinimum", "minItems", "default"):
        assert f'"{word}":' not in text
    assert schema["$defs"]["Shot"]["properties"]["prompt"]["description"].endswith("(maxLength: 4000)")
    assert "title" in schema["properties"]  # the field called title, not the annotation
    assert schema["$defs"]["Shot"]["additionalProperties"] is False


def claude(monkeypatch, tmp_path, result, code=0):
    """A stand-in for the claude program that prints what the real one prints, and records how it was called."""
    seen = {}

    def run(args, **kw):
        seen.update(args=args, **kw)
        return code, json.dumps({"type": "system"}) + "\n" + json.dumps({"type": "result", **result}) + "\n", ""

    monkeypatch.setattr(llm, "run_program", run)
    monkeypatch.setattr(llm, "program", lambda name, hint: name)
    settings = Settings(data_dir=tmp_path, llm_provider="claude_code", openrouter_api_key="or-key-1")
    return seen, lambda: llm.complete_json(settings, "sys", "user", Answer, tick=lambda: None)


OK = {"subtype": "success", "is_error": False, "stop_reason": "tool_use"}


def test_claude_command(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "x")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sign-in")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "secret")
    seen, ask = claude(monkeypatch, tmp_path, OK | {"structured_output": {"name": "fox", "count": 1}})
    assert ask().name == "fox"
    args = seen["args"]
    assert args[args.index("--tools") + 1] == "" and args[args.index("--setting-sources") + 1] == ""
    assert {"--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert "secret" not in seen["env"].values()
    assert not {"CLAUDECODE", "CLAUDE_CODE_SESSION_ID"} & set(seen["env"])
    assert seen["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "sign-in"
    assert json.loads(seen["stdin"])["message"]["content"][0]["text"] == "user"


@pytest.mark.parametrize(
    ("result", "kind", "words"),
    [
        ({"is_error": True, "result": "Not logged in"}, ProviderError, "Not logged in.*Terminal"),
        ({"is_error": True, "stop_reason": "refusal", "result": "flagged"}, ModerationError, "flagged"),
        ({"stop_reason": "max_tokens", "result": "{"}, ProviderError, "cut off"),
    ],
)
def test_claude_failures(monkeypatch, tmp_path, result, kind, words):
    _, ask = claude(monkeypatch, tmp_path, OK | result)
    with pytest.raises(kind, match=words):
        ask()


@pytest.mark.parametrize("seconds", [5, 45, 900])
def test_mock_script(tmp_path, seconds):
    script = llm.complete_json(Settings(data_dir=tmp_path, mock=True), "s", f"Make a {seconds} second film", Script, tick=lambda: None)
    assert script.planned_seconds == pytest.approx(seconds)


def test_program_is_killed_when_cancelled_and_on_timeout(monkeypatch):
    children = []
    start = subprocess.Popen
    monkeypatch.setattr(local.subprocess, "Popen", lambda *a, **kw: children.append(start(*a, **kw)) or children[-1])
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]

    def cancel():
        raise Cancelled("stop")

    with pytest.raises(Cancelled):
        local.run_program(sleeper, tick=cancel, timeout=60)
    with pytest.raises(FactoryError, match="longer than"):
        local.run_program(sleeper, tick=lambda: None, timeout=1)
    assert [child.returncode for child in children] == [-signal.SIGKILL] * 2


def test_large_input_and_output_pass_through():
    big = "x" * 3_000_000
    echo = [sys.executable, "-c", "import sys,time; d=sys.stdin.read(); time.sleep(1.5); sys.stdout.write(d)"]
    assert local.run_program(echo, stdin=big, tick=lambda: None, timeout=60) == (0, big, "")
