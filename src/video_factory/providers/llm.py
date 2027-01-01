"""Asks a language model for an answer in a fixed format, through OpenRouter or the `claude` command."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ..config import OPENROUTER_BASE_URL, Settings
from ..errors import ConfigError, ModerationError, ProviderError
from ..models import Script
from . import mock
from .http import Http
from .images import data_url
from .local import Tick, program, run_program

MAX_OUTPUT_TOKENS = 64_000  # a script of 150 shots is about 40,000
TIMEOUT = 1800
IMAGE_SIDE = 1568
WEB_SEARCHES = 8

OnCost = Callable[[float], None]


def complete_json[M: BaseModel](
    settings: Settings,
    system: str,
    user: str,
    model_cls: type[M],
    *,
    images: Sequence[Path] = (),
    tick: Tick,
    on_cost: OnCost | None = None,
    web: bool = False,
    timeout: float = TIMEOUT,
) -> M:
    """Return a valid `model_cls`. An invalid answer is sent back once, with its mistakes, to be corrected.

    on_cost gets the real price of each OpenRouter call. The `claude` command uses the plan that the user is
    signed in with, so it reports nothing. `web` lets the model search the web before it answers.
    """
    if settings.mock:
        if not issubclass(model_cls, Script):
            raise ConfigError(f"Practice mode (VF_MOCK=1) has no example of {model_cls.__name__}.")
        return model_cls.model_validate(mock.script(user).model_dump())
    schema = portable_schema(model_cls.model_json_schema())
    ask = _ask_claude if settings.llm_provider == "claude_code" else _ask_openrouter
    request = user
    for repair in (False, True):
        answer = ask(settings, system, request, model_cls.__name__, schema, images, tick, on_cost, web, timeout)
        try:
            return model_cls.model_validate(answer if isinstance(answer, dict) else _parse(answer))
        except ValueError as error:  # includes pydantic's ValidationError
            problems = _problems(error)
            if repair:
                raise ProviderError(f"The script writer twice gave an answer that does not fit: {problems}", retryable=True) from None
        previous = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        request = (
            f"{user}\n\nYou already answered this, but the answer was not valid.\n<answer>\n{previous}\n</answer>\n"
            f"<problems>\n{problems}\n</problems>\nGive the whole answer again with only these problems corrected."
        )
    raise AssertionError("unreachable")


def portable_schema(schema: dict) -> dict:
    """Reduce a pydantic schema to what strict structured output accepts.

    Limits such as maxLength are refused or ignored by providers, so they move into the description; pydantic
    checks them afterwards. Every property becomes required, because optional ones make strict schemas too complex.
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules
    """
    limits = ("minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems", "pattern")

    def convert(node: Any) -> Any:
        if isinstance(node, list):
            return [convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict = {}
        for key, value in node.items():
            if key in ("properties", "$defs"):
                out[key] = {name: convert(child) for name, child in value.items()}
            elif key not in ("title", "default", *limits):
                out[key] = convert(value)
        notes = [f"{key}: {node[key]}" for key in limits if key in node]
        if notes:
            out["description"] = " ".join(filter(None, [out.get("description"), f"({', '.join(notes)})"]))
        if "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    return convert(schema)


# --- OpenRouter ---------------------------------------------------------------------
def _ask_openrouter(
    settings: Settings,
    system: str,
    user: str,
    name: str,
    schema: dict,
    images: Sequence[Path],
    tick: Tick,
    on_cost: OnCost | None,
    web: bool,
    timeout: float,
) -> str:
    content: Any = user
    if images:
        content = [{"type": "image_url", "image_url": {"url": data_url(p, IMAGE_SIDE)}} for p in images]
        content.append({"type": "text", "text": user})
    body = {
        "model": settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
        "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
    }
    if web:
        # https://openrouter.ai/docs/guides/features/server-tools/web-search
        limits = {"max_results": 5, "max_uses": WEB_SEARCHES, "max_total_results": 5 * WEB_SEARCHES}
        body["tools"] = [{"type": "openrouter:web_search", "parameters": limits}]
    http = Http(settings)
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    try:
        answer = http.request("POST", url, json=body, tick=tick, timeout=timeout)
    except ModerationError:
        raise
    except ProviderError as error:
        if error.status != 400:
            raise
        # Not every model takes a schema, or one this large. Nothing was charged, so describe it in words instead.
        del body["response_format"]
        body["messages"][0]["content"] = (
            f"{system}\n\nAnswer with one JSON object and nothing else. It must follow this JSON Schema:\n{json.dumps(schema)}"
        )
        answer = http.request("POST", url, json=body, tick=tick, timeout=timeout)

    cost = (answer.get("usage") or {}).get("cost")
    if on_cost and cost:
        on_cost(float(cost))
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    reason = choice.get("finish_reason")
    if message.get("refusal") or reason == "content_filter":
        raise ModerationError(f"{settings.llm_model} refused to write this: {http.scrub(message.get('refusal') or 'no reason given')}")
    if reason == "length":
        raise _too_long()
    text = message.get("content") or ""
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    if reason == "error" or not text.strip():
        raise ProviderError(f"{settings.llm_model} gave no answer.", retryable=True)
    return text


# --- Claude Code --------------------------------------------------------------------
def _ask_claude(
    settings: Settings,
    system: str,
    user: str,
    name: str,
    schema: dict,
    images: Sequence[Path],
    tick: Tick,
    on_cost: OnCost | None,
    web: bool,
    timeout: float,
) -> dict | str:
    """One answer from the `claude` command: no tools (web search if asked), no settings, no MCP servers, nothing saved.

    Always uses stream-json, because that is the input format that carries pictures.
    """
    content: list[dict] = []
    for path in images:
        head, _, encoded = data_url(path, IMAGE_SIDE).partition(";base64,")
        source = {"type": "base64", "media_type": head.removeprefix("data:"), "data": encoded}
        content.append({"type": "image", "source": source})
    content.append({"type": "text", "text": user})
    message = {"type": "user", "message": {"role": "user", "content": content}}
    args = [program("claude", "Install Claude Code, or set VF_LLM_PROVIDER=openrouter in .env."), "-p"]
    args += ["--model", settings.claude_code_model, "--system-prompt", system]
    args += ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    args += ["--json-schema", json.dumps(schema), "--tools", "WebSearch" if web else "", "--strict-mcp-config"]
    if web:
        args += ["--allowedTools", "WebSearch"]
    args += ["--setting-sources", "", "--no-session-persistence"]
    with tempfile.TemporaryDirectory(prefix="video-factory-") as empty:
        code, stdout, stderr = run_program(
            args, stdin=json.dumps(message) + "\n", env=claude_environment(), cwd=Path(empty), tick=tick, timeout=timeout
        )
    result = _last_result(stdout)
    said = Http(settings).scrub(str(result.get("result") or stderr.strip()[-400:] or f"exit code {code}"))
    if result.get("stop_reason") == "refusal":
        raise ModerationError(f"Claude refused to write this: {said}")
    if result.get("stop_reason") == "max_tokens" or "output token maximum" in said:
        raise _too_long()
    if code != 0 or result.get("is_error") or result.get("subtype") != "success":
        raise ProviderError(f"The claude command failed: {said}. If it is not signed in, run `claude` in Terminal once.")
    return result.get("structured_output") or str(result.get("result") or "")


def claude_environment() -> dict[str, str]:
    """This process's environment without API keys, and without the marks of a Claude Code session around us.

    This is the one place besides config.py that touches the environment: a child program needs PATH, HOME
    and the user's own sign-in settings.
    """
    keep = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")
    drop = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_AGENT_", "CLAUDE_PID", "CLAUDE_EFFORT", "AI_AGENT", "ANTHROPIC_API_KEY")
    drop += ("OPENROUTER_API_KEY", "ELEVENLABS_API_KEY", "OPENRELAY_API_KEY")
    env = {k: v for k, v in os.environ.items() if k in keep or not k.startswith(drop)}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
    return env


def _last_result(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return event
    return {}


# --- answers ------------------------------------------------------------------------
def _parse(text: str) -> Any:
    """JSON, also when it is wrapped in a code fence or in a sentence."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    body = fenced.group(1) if fenced else text[text.find("{") : text.rfind("}") + 1]
    return json.loads(body or text)


def _problems(error: ValueError) -> str:
    if not isinstance(error, ValidationError):
        return f"it is not valid JSON ({error})"
    items = [f"{'.'.join(map(str, e['loc'])) or 'whole answer'}: {e['msg']}" for e in error.errors()]
    more = f"; and {len(items) - 15} more" if len(items) > 15 else ""
    return "; ".join(items[:15]) + more


def _too_long() -> ProviderError:
    return ProviderError("The script was cut off because it became too long. Ask for a shorter video or fewer shots.")
