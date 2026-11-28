"""Synchronous model clients. Credentials are looked up only when sending a request."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from http.client import IncompleteRead
from typing import Any, Literal, Protocol

from .schema import CharacterCard, parse_card_markdown, render_card_markdown


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    provider_data: Any = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str
    model: str
    usage: dict[str, int]
    raw: Any
    provider_data: Any = None


class LLMClient(Protocol):
    def complete(self, messages: list[LLMMessage], *, tools: list[ToolDefinition] | None = None,
                 tool_choice: str = "auto", temperature: float | None = 0.0,
                 max_tokens: int = 1024, response_format: dict | None = None) -> LLMResponse: ...


def _call(call_id: str, name: str, arguments: str) -> ToolCall:
    args = json.loads(arguments)
    if not isinstance(args, dict):
        raise ValueError("function arguments must be a JSON object")
    return ToolCall(call_id, name, args)


def _definition(tool: ToolDefinition) -> dict:
    return {"name": tool.name, "description": tool.description, "parameters": tool.parameters}


def _usage(raw: dict) -> dict[str, int]:
    usage = raw.get("usage") or {}
    out = {k: v for k, v in usage.items() if type(v) is int}
    for detail_key in ("input_tokens_details", "output_tokens_details",
                       "prompt_tokens_details", "completion_tokens_details"):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            for k, v in details.items():
                if type(v) is int:
                    out.setdefault(k, v)
    return out


_http_history: ContextVar[list | None] = ContextVar("http_history", default=None)


@contextmanager
def capture_http_responses():
    """Keep raw transport replies for one writer call, including automatic retries."""
    history = []
    token = _http_history.set(history)
    try:
        yield history
    finally:
        _http_history.reset(token)


def _capture_http_body(status, content):
    history = _http_history.get()
    if history is not None:
        try:
            raw = json.loads(content)
        except (ValueError, UnicodeDecodeError):
            try:
                raw = content.decode("utf-8")
            except UnicodeDecodeError:
                raw = {"base64": base64.b64encode(content).decode("ascii")}
        history.append({"status_code": status, "raw": raw})


@dataclass
class _HTTPClient:
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    allow_empty_api_key: bool = False
    reasoning_effort: str | None = None
    timeout_s: float = 60
    max_retries: int = 2

    def _post(self, endpoint: str, payload: dict) -> dict:
        if self.max_retries < 0 or self.timeout_s <= 0:
            raise ValueError("invalid HTTP retry count or timeout")
        key = os.environ.get(self.api_key_env)
        if not key and not self.allow_empty_api_key:
            raise ValueError(f"missing API key in environment variable {self.api_key_env}")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self.base_url.rstrip("/") + endpoint,
                                         data=json.dumps(payload).encode(), headers=headers)
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as stream:
                    content = stream.read()
                    status = getattr(stream, "status", 200)
                    try:
                        raw = json.loads(content)
                    except ValueError:
                        _capture_http_body(status, content)
                        raise
                    history = _http_history.get()
                    if history is not None:
                        history.append({"status_code": status, "raw": raw})
                    return raw
            except urllib.error.HTTPError as exc:
                with exc:
                    if _http_history.get() is not None:
                        _capture_http_body(exc.code, exc.read())
                if (exc.code != 429 and not 500 <= exc.code <= 599) or attempt == self.max_retries:
                    raise RuntimeError(f"model endpoint returned HTTP {exc.code}") from None
            except (OSError, IncompleteRead):
                if attempt == self.max_retries:
                    raise ConnectionError("model endpoint connection failed") from None
            time.sleep(min(2 ** attempt, 16))


def _chat_message(msg: LLMMessage) -> dict:
    data = {"role": msg.role, "content": msg.content}
    if msg.tool_calls:
        data["tool_calls"] = [
            {"id": call.id, "type": "function", "function": {
                "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)}}
            for call in msg.tool_calls
        ]
        if msg.provider_data and "reasoning_content" in msg.provider_data:
            data["reasoning_content"] = msg.provider_data["reasoning_content"]
    if msg.role == "tool":
        data["tool_call_id"] = msg.tool_call_id
    return data


@dataclass
class OpenAIChatClient(_HTTPClient):
    max_token_field: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"

    def complete(self, messages, *, tools=None, tool_choice="auto", temperature=0.0,
                 max_tokens=1024, response_format=None) -> LLMResponse:
        payload = self.request_body(messages, tools=tools, tool_choice=tool_choice,
                                    temperature=temperature, max_tokens=max_tokens,
                                    response_format=response_format)
        return self.parse_response(self._post("/chat/completions", payload))

    def request_body(self, messages, *, tools=None, tool_choice="auto", temperature=0.0,
                 max_tokens=1024, response_format=None) -> dict:
        if self.max_token_field not in {"max_completion_tokens", "max_tokens"}:
            raise ValueError("unknown chat token limit field")
        payload = {"model": self.model, "messages": [_chat_message(m) for m in messages],
                   self.max_token_field: max_tokens}
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = [{"type": "function", "function": _definition(t)} for t in tools]
            payload["tool_choice"] = tool_choice
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if response_format:
            payload["response_format"] = response_format
        return payload

    @staticmethod
    def parse_response(raw: dict) -> LLMResponse:
        choice = raw["choices"][0]
        msg = choice["message"]
        calls = [_call(c["id"], c["function"]["name"], c["function"]["arguments"])
                 for c in msg.get("tool_calls") or []]
        native = {k: msg[k] for k in ("reasoning_content",) if k in msg}
        return LLMResponse(msg.get("content") or "", calls, choice["finish_reason"],
                           raw["model"], _usage(raw), raw, native or None)


@dataclass
class OpenAIResponsesClient(_HTTPClient):
    instructions: str | None = None

    def complete(self, messages, *, tools=None, tool_choice="auto", temperature=0.0,
                 max_tokens=1024, response_format=None) -> LLMResponse:
        payload = self.request_body(messages, tools=tools, tool_choice=tool_choice,
                                    temperature=temperature, max_tokens=max_tokens,
                                    response_format=response_format)
        return self.parse_response(self._post("/responses", payload))

    def request_body(self, messages, *, tools=None, tool_choice="auto", temperature=0.0,
                 max_tokens=1024, response_format=None) -> dict:
        instructions = [self.instructions] if self.instructions else []
        inputs = []
        for msg in messages:
            if msg.role == "system":
                instructions.append(msg.content)
            elif msg.role == "tool":
                inputs.append({"type": "function_call_output", "call_id": msg.tool_call_id,
                               "output": msg.content})
            elif msg.role == "assistant" and msg.provider_data and "output" in msg.provider_data:
                inputs.extend(msg.provider_data["output"])
            else:
                if msg.content:
                    inputs.append({"role": msg.role, "content": msg.content})
                inputs.extend({"type": "function_call", "call_id": c.id, "name": c.name,
                               "arguments": json.dumps(c.arguments)} for c in msg.tool_calls)
        payload = {"model": self.model, "input": inputs, "max_output_tokens": max_tokens}
        if instructions:
            payload["instructions"] = "\n\n".join(instructions)
        if temperature is not None:
            payload["temperature"] = temperature
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if tools:
            payload["tools"] = [{"type": "function", **_definition(t)} for t in tools]
            payload["tool_choice"] = tool_choice
        if response_format:
            fmt = dict(response_format)
            if fmt.get("type") == "json_schema" and "json_schema" in fmt:
                fmt.update(fmt.pop("json_schema"))
            payload["text"] = {"format": fmt}
        return payload

    @staticmethod
    def parse_response(raw: dict) -> LLMResponse:
        calls, chunks, final_chunks = [], [], []
        for item in raw["output"]:
            if item["type"] == "function_call":
                calls.append(_call(item["call_id"], item["name"], item["arguments"]))
            elif item["type"] == "message":
                texts = [c["text"] for c in item["content"] if c["type"] == "output_text"]
                if item.get("phase") == "final_answer":
                    final_chunks.extend(texts)
                chunks.extend(texts)
            elif item["type"] == "output_text":
                chunks.append(item["text"])
        finish = raw.get("status", "completed")
        if finish == "completed":
            finish = "tool_calls" if calls else "stop"
        return LLMResponse("".join(final_chunks or chunks), calls, finish, raw["model"], _usage(raw), raw,
                           {"output": raw["output"]})


def _mock_scene_text(user: str) -> str:
    header, dialogue = user.split("\n\nDialogue:\n", 1)
    scene_id, present = header.split("\n", 1)
    turns = [line.split(": ", 1) for line in dialogue.splitlines() if ": " in line]
    text = "SKIP"
    if len(turns) > 2:
        first, words = turns[0]
        last = turns[-1][0]
        text = (f"# {scene_id.removeprefix('Scene: ')}\n- {present}\n"
                f"- Mentioned: \n- Keywords: {first}\n- Status: ongoing\n"
                f"## What Happened\n{first} says {words}\n"
                f"## Emotion & Relation\n- {last} responds in this scene.")
    return text


@dataclass
class MockLLMClient:
    """Offline fixture. Modes 'direct' and 'search' force the recognizer's first decision."""
    mode: Literal["auto", "direct", "search"] = "auto"
    model: str = "offline-mock"

    def complete(self, messages, *, tools=None, tool_choice="auto", temperature=0.0,
                 max_tokens=1024, response_format=None) -> LLMResponse:
        system = messages[0].content
        user = next(m.content for m in messages if m.role == "user")
        calls = []
        if system.startswith("Write a scene memory"):
            text = _mock_scene_text(user)
        elif system.startswith("Update a character card"):
            data = json.loads(user)
            if data["previous_card"]:
                card = parse_card_markdown(data["previous_card"])
                card.card_id, card.season_end = data["card_id"], data["season_end"]
            else:
                card = CharacterCard(character=data["character"], season_end=data["season_end"],
                                     card_id=data["card_id"], traits_habits=[], relationships=[],
                                     recent_arcs=[])
            if data["season_memories"]:
                last = data["season_memories"][-1]
                arc = last.split("## What Happened\n", 1)[1].splitlines()[0]
                card.recent_arcs = [*card.recent_arcs, arc][-3:]
            text = render_card_markdown(card)
        else:
            data = json.loads(user)
            target = data["target"]
            cue = re.search(r"\b(remember|again|breakup|used to|last time)\b",
                            json.dumps([data["local_dialogue"], target]), re.I)
            if (tools and not any(m.role == "tool" for m in messages)
                    and (self.mode == "search" or self.mode == "auto" and cue)):
                calls = [ToolCall("mock-search-1", "search_memory", {
                    "people": [target["speaker"]], "keywords": [cue[0] if cue else "history"]})]
                text = ""
            else:
                emotion = "surprise" if "!" in target["text"] else "neutral"
                text = json.dumps({"emotion": emotion, "reason": "Based on the speaker's wording."})
        reason = "tool_calls" if calls else "stop"
        raw = {"model": self.model, "text": text, "finish_reason": reason,
               "tool_calls": [vars(c) for c in calls]}
        return LLMResponse(text, calls, reason, self.model, {}, raw)
