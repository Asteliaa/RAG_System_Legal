"""LLM access behind one small interface.

Any OpenAI-compatible endpoint works: Hugging Face Inference Providers (default), Ollama,
LM Studio, vLLM, llama.cpp server or TGI. Switching is a configuration change only.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from compliance_assistant.config import Settings

log = logging.getLogger(__name__)

Message = dict[str, str]
T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLM(Protocol):
    def complete(self, messages: list[Message], *, small: bool = False) -> str: ...
    def stream(self, messages: list[Message], *, small: bool = False) -> Iterator[str]: ...


class LLMError(RuntimeError):
    pass


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",
            timeout=settings.llm_timeout_seconds,
        )

    def _model(self, small: bool) -> str:
        return self.settings.llm_small_model if small else self.settings.llm_model

    def _messages(self, messages: list[Message]) -> list[Message]:
        """Qwen3 hybrid models reason before answering unless told `/no_think`. The agents
        get their checking from the verification node, so thinking is off by default."""
        if self.settings.llm_thinking or not messages:
            return messages
        first, *rest = messages
        if first["role"] == "system":
            return [{**first, "content": first["content"] + "\n/no_think"}, *rest]
        return [{"role": "system", "content": "/no_think"}, *messages]

    def complete(self, messages: list[Message], *, small: bool = False) -> str:
        resp = self.client.chat.completions.create(
            model=self._model(small),
            messages=self._messages(messages),  # type: ignore[arg-type]
            temperature=self.settings.llm_temperature,
        )
        return strip_reasoning(resp.choices[0].message.content or "")

    def stream(self, messages: list[Message], *, small: bool = False) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self._model(small),
            messages=self._messages(messages),  # type: ignore[arg-type]
            temperature=self.settings.llm_temperature,
            stream=True,
        )
        in_think = False
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            # Drop Qwen3-style <think> blocks from the user-facing stream.
            if "<think>" in delta:
                in_think = True
                delta = delta.split("<think>", 1)[0]
            if in_think:
                if "</think>" not in delta:
                    continue
                in_think = False
                delta = delta.split("</think>", 1)[1]
            if delta:
                yield delta


def strip_reasoning(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def extract_json(text: str) -> dict:
    """Parse the first JSON object in a model response (tolerates code fences / prose)."""
    text = strip_reasoning(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        raise LLMError(f"No JSON object in model output: {text[:200]!r}")
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise LLMError(f"Unterminated JSON object in model output: {text[:200]!r}")


def complete_json[T: BaseModel](
    llm: LLM, messages: list[Message], schema: type[T], *, small: bool = False, retries: int = 1
) -> T:
    """Ask for JSON, validate it against `schema`, re-ask once with the error on failure."""
    msgs = list(messages)
    last_err: Exception | None = None
    for _ in range(retries + 1):
        raw = llm.complete(msgs, small=small)
        try:
            return schema.model_validate(extract_json(raw))
        except (LLMError, ValidationError, json.JSONDecodeError) as err:
            last_err = err
            log.warning("LLM returned invalid JSON for %s: %s", schema.__name__, err)
            msgs = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"Your reply was not valid JSON for the schema ({err}). "
                    "Reply with the JSON object only.",
                },
            ]
    raise LLMError(f"Could not get valid {schema.__name__} from the model: {last_err}")


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "fake":
        from compliance_assistant.llm.fake import FakeLLM

        return FakeLLM()
    return OpenAICompatibleLLM(settings)
