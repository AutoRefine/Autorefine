"""A small, injectable client for OpenAI-compatible chat endpoints."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class ModelClientError(RuntimeError):
    """Base class for model integration failures."""


class MissingModelDependencyError(ModelClientError):
    """Raised when the optional OpenAI SDK is needed but unavailable."""


class ModelRequestError(ModelClientError):
    """Raised when an API request does not succeed."""

    def __init__(self, message: str, *, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class ModelResponseError(ModelClientError):
    """Raised when an API response violates the expected contract."""


@dataclass(frozen=True)
class TokenUsage:
    """Token accounting reported by the model provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation requested by an assistant message."""

    call_id: str
    name: str
    arguments: Mapping[str, Any]
    raw_arguments: str

    @property
    def id(self) -> str:
        """Return the provider's tool-call identifier."""

        return self.call_id


@dataclass(frozen=True)
class CompletionResponse:
    """A text completion and its provider metadata."""

    text: str
    model: str
    finish_reason: str | None
    usage: TokenUsage


@dataclass(frozen=True)
class ChatResponse:
    """An assistant message, including any requested tool calls."""

    content: str | None
    tool_calls: tuple[ToolCall, ...]
    model: str
    finish_reason: str | None
    usage: TokenUsage


class OpenAICompatibleClient:
    """Call an OpenAI-compatible ``chat.completions`` endpoint.

    Passing ``client`` keeps the OpenAI SDK optional and makes experiments
    straightforward to test without network access.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must not be empty")
        if (
            not isinstance(max_retries, int)
            or isinstance(max_retries, bool)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must not be negative")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")

        self.model = model
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._client = client or _create_sdk_client(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def complete(
        self,
        system: str,
        prompt: str,
        **request_options: Any,
    ) -> CompletionResponse:
        """Return a plain-text completion for a system and user prompt."""

        if not isinstance(system, str) or not system.strip():
            raise ValueError("system must not be empty")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must not be empty")
        response = self.chat(
            messages=(
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ),
            **request_options,
        )
        if response.tool_calls:
            raise ModelResponseError(
                "Text completion unexpectedly returned tool calls"
            )
        if response.content is None:
            raise ModelResponseError("Text completion returned no content")
        return CompletionResponse(
            text=response.content,
            model=response.model,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )

    def complete_text(
        self,
        system: str,
        prompt: str,
        **request_options: Any,
    ) -> str:
        """Adapt :meth:`complete` to AutoRefine's injected ``TextModel``."""

        return self.complete(system, prompt, **request_options).text

    def __call__(self, system: str, prompt: str) -> str:
        """Use the client directly where AutoRefine expects a ``TextModel``."""

        return self.complete_text(system, prompt)

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: Any | None = None,
        **request_options: Any,
    ) -> ChatResponse:
        """Return one structured assistant message."""

        if not messages:
            raise ValueError("messages must not be empty")
        reserved = {"model", "messages", "tools", "tool_choice"}
        conflicts = reserved.intersection(request_options)
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise ValueError(f"request options contain reserved fields: {names}")

        request: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            **request_options,
        }
        if tools is not None:
            request["tools"] = [dict(tool) for tool in tools]
        if tool_choice is not None:
            request["tool_choice"] = tool_choice

        raw_response = self._request(request)
        return _parse_chat_response(raw_response)

    def _request(self, request: Mapping[str, Any]) -> Any:
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return self._client.chat.completions.create(**request)
            except Exception as error:
                if attempt == attempts or not _is_retryable(error):
                    message = (
                        f"Model request failed after {attempt} attempt(s): "
                        f"{error}"
                    )
                    raise ModelRequestError(
                        message,
                        attempts=attempt,
                    ) from error
                self._sleep(self.backoff_seconds * (2 ** (attempt - 1)))
        raise AssertionError("unreachable")


def _create_sdk_client(
    *,
    api_key: str | None,
    base_url: str | None,
    timeout: float | None,
) -> Any:
    try:
        from openai import OpenAI
    except ImportError as error:
        raise MissingModelDependencyError(
            "The OpenAI SDK is required when no client is injected; "
            "install the 'openai' package or pass client=..."
        ) from error

    options: dict[str, Any] = {"max_retries": 0}
    if api_key is not None:
        options["api_key"] = api_key
    if base_url is not None:
        options["base_url"] = base_url
    if timeout is not None:
        options["timeout"] = timeout
    return OpenAI(**options)


def _parse_chat_response(response: Any) -> ChatResponse:
    choices = _field(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        raise ModelResponseError("Model response does not contain choices")
    if not choices:
        raise ModelResponseError("Model response contains no choices")

    choice = choices[0]
    message = _field(choice, "message")
    if message is None:
        raise ModelResponseError("Model response choice has no message")
    content = _field(message, "content")
    if content is not None and not isinstance(content, str):
        raise ModelResponseError("Assistant message content must be text or null")

    raw_tool_calls = _field(message, "tool_calls", ()) or ()
    if not isinstance(raw_tool_calls, Sequence) or isinstance(
        raw_tool_calls,
        (str, bytes),
    ):
        raise ModelResponseError("Assistant tool_calls must be a sequence")
    tool_calls = tuple(_parse_tool_call(item) for item in raw_tool_calls)
    if content is None and not tool_calls:
        raise ModelResponseError(
            "Assistant message must contain content or tool calls"
        )

    model = _field(response, "model", "")
    if not isinstance(model, str):
        raise ModelResponseError("Model response model must be a string")
    finish_reason = _field(choice, "finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ModelResponseError("finish_reason must be a string or null")
    return ChatResponse(
        content=content,
        tool_calls=tool_calls,
        model=model,
        finish_reason=finish_reason,
        usage=_parse_usage(_field(response, "usage")),
    )


def _parse_tool_call(value: Any) -> ToolCall:
    call_id = _field(value, "id")
    function = _field(value, "function")
    name = _field(function, "name")
    raw_arguments = _field(function, "arguments")
    if not isinstance(call_id, str) or not call_id:
        raise ModelResponseError("Tool call id must be a non-empty string")
    if not isinstance(name, str) or not name:
        raise ModelResponseError("Tool call name must be a non-empty string")
    if not isinstance(raw_arguments, str):
        raise ModelResponseError("Tool call arguments must be a JSON string")
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as error:
        raise ModelResponseError(
            f"Tool call '{name}' arguments are not valid JSON"
        ) from error
    if not isinstance(arguments, Mapping):
        raise ModelResponseError(
            f"Tool call '{name}' arguments must decode to an object"
        )
    return ToolCall(
        call_id=call_id,
        name=name,
        arguments=dict(arguments),
        raw_arguments=raw_arguments,
    )


def _parse_usage(value: Any) -> TokenUsage:
    if value is None:
        return TokenUsage()
    fields = {
        "prompt_tokens": _field(value, "prompt_tokens", 0),
        "completion_tokens": _field(value, "completion_tokens", 0),
        "total_tokens": _field(value, "total_tokens", 0),
    }
    if any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for item in fields.values()
    ):
        raise ModelResponseError("Token usage values must be non-negative integers")
    return TokenUsage(**fields)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _is_retryable(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is None:
        return True
    return status_code in {408, 409, 429} or status_code >= 500
