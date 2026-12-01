"""Асинхронный клиент бесплатных моделей OpenRouter Chat Completions."""

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import aiohttp

from app.config import OPENROUTER_API_BASE_URL, ConfigError, Settings, parse_openrouter_models
from app.tracing import llm_metadata

logger = logging.getLogger("app.llm")


class LLMError(Exception):
    code = "api_error"
    user_message = "Сервис модели временно недоступен. Попробуйте позже."


class LLMTimeout(LLMError):
    code = "timeout"
    user_message = "Модель не ответила вовремя. Попробуйте ещё раз."


class LLMInvalidResponse(LLMError):
    code = "invalid_response"
    user_message = "Модель вернула некорректный ответ. Попробуйте ещё раз."


class LLMUnavailable(LLMError):
    code = "free_pool_unavailable"
    user_message = "Бесплатные модели сейчас недоступны. Попробуйте позже."


class LLMQuotaError(LLMError):
    code = "account_quota"
    user_message = "Лимит бесплатных запросов OpenRouter исчерпан. Попробуйте позже."


class LLMAuthError(LLMError):
    code = "authorization"
    user_message = "Доступ к OpenRouter не настроен. Проверьте ключ API."


class LLMRequestError(LLMError):
    code = "request_rejected"
    user_message = "OpenRouter отклонил запрос. Измените формулировку или настройки."


@dataclass(frozen=True)
class NativeToolCall:
    id: str
    name: str
    arguments: str

    def as_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    provider: str | None
    usage: dict[str, int] | None
    request_id: str
    tool_calls: tuple[NativeToolCall, ...] = ()
    version: str | None = None
    endpoint: str | None = None
    cost: float | None = None


@dataclass(frozen=True)
class _RetryableError(Exception):
    status: int | None = None
    retry_after: float = 0.0


_STOP_TYPES = {
    "authentication",
    "permission_denied",
    "payment_required",
    "invalid_request",
    "invalid_prompt",
    "content_policy_violation",
    "refusal",
}
_RETRY_TYPES = {
    "rate_limit_exceeded",
    "provider_overloaded",
    "provider_unavailable",
    "timeout",
    "server",
}


def _error_type(data: object) -> str | None:
    if not isinstance(data, dict) or not isinstance(data.get("error"), dict):
        return None
    error = data["error"]
    metadata = error.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("error_type"), str):
        return metadata["error_type"].lower()
    if isinstance(error.get("type"), str):
        return error["type"].lower()
    return None


def _retry_after(headers: Any) -> float:
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return 0.0
    try:
        seconds = float(raw)
        return max(0.0, seconds) if math.isfinite(seconds) else 0.0
    except (TypeError, ValueError):
        try:
            target = parsedate_to_datetime(str(raw))
            return max(0.0, (target - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def _is_account_limit(headers: Any) -> bool:
    lower = {str(key).lower(): value for key, value in headers.items()}
    if "x-ratelimit-limit" not in lower:
        return False
    try:
        remaining = float(lower["x-ratelimit-remaining"])
        return math.isfinite(remaining) and remaining <= 0
    except (KeyError, TypeError, ValueError):
        return False


def _no_providers_available(data: object, model: str) -> bool:
    if not isinstance(data, dict):
        return False
    metadata = data.get("openrouter_metadata")
    if not isinstance(metadata, dict):
        return False
    endpoints = metadata.get("endpoints")
    return (
        metadata.get("requested") == model
        and metadata.get("attempt") == 0
        and isinstance(endpoints, dict)
        and isinstance(endpoints.get("total"), int)
        and endpoints["total"] > 0
        and isinstance(endpoints.get("available"), list)
        and bool(endpoints["available"])
    )


def _selected_endpoint(data: dict[str, Any]) -> dict[str, Any]:
    metadata = data.get("openrouter_metadata")
    if isinstance(metadata, dict):
        endpoints = metadata.get("endpoints")
        if isinstance(endpoints, dict) and isinstance(endpoints.get("available"), list):
            for endpoint in endpoints["available"]:
                if isinstance(endpoint, dict) and endpoint.get("selected") is True:
                    return endpoint
    return {}


def _label(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 /._:+()'-]{0,159}", value):
        return value
    return None


def _parse_call(raw: object) -> NativeToolCall:
    if not isinstance(raw, dict) or raw.get("type") != "function":
        raise LLMInvalidResponse
    call_id, function = raw.get("id"), raw.get("function")
    if (
        not isinstance(call_id, str)
        or not re.fullmatch(r"[A-Za-z0-9_:-]{1,128}", call_id)
        or not isinstance(function, dict)
    ):
        raise LLMInvalidResponse
    name, arguments = function.get("name"), function.get("arguments")
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
        or not isinstance(arguments, str)
        or len(arguments) > 4096
    ):
        raise LLMInvalidResponse
    return NativeToolCall(call_id, name, arguments)


def _parse_usage(data: object) -> dict[str, int] | None:
    usage_data = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage_data, dict):
        return None
    return {
        key: usage_data[key]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage_data.get(key), int)
        and not isinstance(usage_data[key], bool)
        and usage_data[key] >= 0
    }


def _parse_result(data: object, request_id: str, *, with_tools: bool = False) -> LLMResult:
    if not isinstance(data, dict):
        raise LLMInvalidResponse
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMInvalidResponse
    choice = choices[0]
    message = choice.get("message")
    model = _label(data.get("model"))
    if not isinstance(message, dict) or not model:
        raise LLMInvalidResponse
    content = message.get("content")
    raw_calls = message.get("tool_calls")
    finish = choice.get("finish_reason")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise LLMInvalidResponse
    if raw_calls:
        if (
            not with_tools
            or finish != "tool_calls"
            or len(raw_calls) > 32
            or content is not None
            and not isinstance(content, str)
        ):
            raise LLMInvalidResponse
        calls = tuple(_parse_call(raw_call) for raw_call in raw_calls)
    else:
        if not isinstance(content, str) or not content.strip() or finish not in (None, "stop"):
            raise LLMInvalidResponse
        calls = ()
    usage_data = data.get("usage")
    usage = _parse_usage(data)
    raw_cost = usage_data.get("cost") if isinstance(usage_data, dict) else None
    cost = (
        float(raw_cost)
        if type(raw_cost) in {int, float} and math.isfinite(raw_cost) and raw_cost >= 0
        else None
    )
    selected = _selected_endpoint(data)
    return LLMResult(
        content or "",
        model,
        _label(selected.get("provider")) or _label(data.get("provider")),
        usage,
        request_id,
        calls,
        _label(selected.get("model")),
        _label(selected.get("provider_slug")),
        cost,
    )


def _classify_error(status: int, data: object, headers: Any, model: str) -> None:
    if status == 200 and isinstance(data, dict) and isinstance(data.get("error"), dict):
        code = data["error"].get("code")
        if isinstance(code, int) and not isinstance(code, bool):
            status = code
    error_type = _error_type(data)
    if status == 429 and _is_account_limit(headers):
        raise LLMQuotaError
    if error_type in _STOP_TYPES:
        if error_type == "authentication":
            raise LLMAuthError
        if error_type == "payment_required":
            raise LLMQuotaError
        raise LLMRequestError
    if status == 401:
        raise LLMAuthError
    if status == 402:
        raise LLMQuotaError
    if status == 404 and _no_providers_available(data, model):
        raise _RetryableError(status, _retry_after(headers))
    if status in {400, 403, 404, 422}:
        raise LLMRequestError
    if status in {408, 429} or status >= 500 or error_type in _RETRY_TYPES:
        raise _RetryableError(status, _retry_after(headers))
    raise LLMError


class OpenRouterChatClient:
    def __init__(self, settings: Settings):
        if settings.openrouter_api_base_url != OPENROUTER_API_BASE_URL:
            raise ConfigError("OPENROUTER_API_BASE_URL: нужен https://openrouter.ai/api/v1.")
        if not settings.openrouter_api_key.strip():
            raise ConfigError("OPENROUTER_API_KEY: укажите ключ OpenRouter.")
        if (
            parse_openrouter_models(",".join(settings.openrouter_models))
            != settings.openrouter_models
        ):
            raise ConfigError("OPENROUTER_MODELS: неверный список моделей.")
        self.settings = settings
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "OpenRouterChatClient":
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.settings.llm_timeout_seconds),
            trust_env=False,
        )
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._session is not None:
            await self._session.close()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        request_id: str,
        *,
        model: str | None = None,
        endpoint: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        if self._session is None:
            raise RuntimeError("LLM-клиент не открыт.")
        if model is not None and model not in self.settings.openrouter_models:
            raise ValueError("Экспериментальная модель не входит в бесплатный пул.")
        if endpoint is not None and model is None:
            raise ValueError("Для закрепления эндпоинта укажите модель.")
        models = (model,) if model else self.settings.openrouter_models
        deadline = time.monotonic() + self.settings.llm_timeout_seconds
        try:
            async with asyncio.timeout(self.settings.llm_timeout_seconds):
                for candidate in models:
                    started = time.monotonic()
                    outcome = "cancelled"
                    logger.info("Начало вызова модели: id=%s model=%s", request_id, candidate)
                    try:
                        provider: dict[str, Any] = {
                            "require_parameters": True,
                            "max_price": {"prompt": 0, "completion": 0, "request": 0},
                            "allow_fallbacks": False,
                        }
                        if endpoint is not None:
                            provider["order"] = [endpoint]
                            provider["only"] = [endpoint]
                        payload = {
                            "model": candidate,
                            "messages": messages,
                            "temperature": temperature,
                            "provider": provider,
                        }
                        if tools:
                            payload.update(tools=tools, tool_choice="auto")
                        async with self._session.post(
                            f"{OPENROUTER_API_BASE_URL}/chat/completions",
                            headers={
                                "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                                "Content-Type": "application/json",
                                "X-OpenRouter-Metadata": "enabled",
                            },
                            json=payload,
                            allow_redirects=False,
                        ) as response:
                            status = response.status
                            headers = response.headers
                            try:
                                data = await response.json(content_type=None)
                            except (ValueError, TypeError, UnicodeDecodeError):
                                data = None
                        if (
                            status < 200
                            or status >= 300
                            or (isinstance(data, dict) and "error" in data)
                        ):
                            _classify_error(status, data, headers, candidate)
                        try:
                            result = _parse_result(data, request_id, with_tools=bool(tools))
                        except LLMInvalidResponse as exc:
                            # Capture only constrained, provider-reported metadata. Never keep
                            # the raw failed response, content or tool arguments in the error.
                            raw_model = data.get("model") if isinstance(data, dict) else None
                            safe = llm_metadata(
                                LLMResult("", raw_model, None, _parse_usage(data), request_id)
                            )
                            exc.model = safe["model_name"]
                            exc.usage = {
                                "prompt_tokens": safe["input_tokens"],
                                "completion_tokens": safe["output_tokens"],
                            }
                            raise
                        outcome = "ok"
                        logger.info(
                            "Ответ модели: id=%s model=%s provider=%s tokens=%s",
                            request_id,
                            result.model,
                            result.provider or "unknown",
                            result.usage.get("total_tokens") if result.usage else "unknown",
                        )
                        return result
                    except _RetryableError as exc:
                        outcome = f"http_{exc.status}" if exc.status else "api_error"
                        remaining = deadline - time.monotonic()
                        if 0 < exc.retry_after < remaining and candidate != models[-1]:
                            await asyncio.sleep(exc.retry_after)
                    except aiohttp.ClientError:
                        outcome = "api_error"
                    except TimeoutError:
                        outcome = "endpoint_timeout"
                        if candidate == models[-1] or time.monotonic() >= deadline:
                            raise LLMTimeout from None
                    except LLMError as exc:
                        outcome = exc.code
                        raise
                    finally:
                        logger.info(
                            "Попытка модели: id=%s model=%s duration_ms=%d result=%s",
                            request_id,
                            candidate,
                            round((time.monotonic() - started) * 1000),
                            outcome,
                        )
                raise LLMUnavailable
        except TimeoutError:
            raise LLMTimeout from None
