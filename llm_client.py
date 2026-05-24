from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import litellm

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
LOGGER.setLevel(logging.INFO)

# Privacy defaults: drop unknown params and disable telemetry.
litellm.drop_params = True
litellm.telemetry = False
litellm.suppress_debug_info = True
litellm.set_verbose = False


class LLMClientError(Exception):
    """Base error for LLMClient."""


class LLMTimeoutError(LLMClientError):
    """Raised when upstream model call times out."""


class LLMServiceError(LLMClientError):
    """Raised when upstream model service fails."""


class LLMJSONError(LLMClientError):
    """Raised when strict JSON generation repeatedly fails."""


@dataclass(slots=True)
class LLMRetryPolicy:
    max_attempts: int = 2
    backoff_seconds: float = 0.5


@dataclass(slots=True)
class LLMClientConfig:
    ollama_base_url: str = "http://localhost:4000"
    # Set LITELLM_PROXY_API_KEY if your LiteLLM proxy requires it.
    litellm_api_key: str = field(
        default_factory=lambda: os.getenv("LITELLM_PROXY_API_KEY", "")
    )
    max_tokens: int = 1200
    timeout_seconds: float = 120.0
    retry_policy: LLMRetryPolicy = field(default_factory=LLMRetryPolicy)
    json_correction_attempts: int = 3


class LLMClient:
    def __init__(self, config: LLMClientConfig | None = None):
        self.config = config or LLMClientConfig()
        self.last_model_used: str | None = None

    @staticmethod
    def _model_variants(model_name: str) -> list[str]:
        return [model_name.strip()]

    def generate_text(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None = None,
    ) -> str:
        return self._call_litellm(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _call_litellm(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None = None,
    ) -> str:
        candidate_models = self._model_variants(model)
        attempts = self.config.retry_policy.max_attempts
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            for idx, model_name in enumerate(candidate_models):
                self.last_model_used = model_name
                try:
                    payload = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "api_base": self.config.ollama_base_url,
                        "api_key": self.config.litellm_api_key,
                        "custom_llm_provider": "openai",
                        "temperature": temperature,
                        "max_tokens": max_tokens
                        if max_tokens is not None
                        else self.config.max_tokens,
                        "timeout": self.config.timeout_seconds,
                    }
                    response = litellm.completion(**payload)
                    return response.choices[0].message.content
                except Exception as exc:
                    last_exc = exc
                    exc_name = type(exc).__name__
                    is_timeout = isinstance(
                        exc, TimeoutError
                    ) or exc_name.lower().startswith("timeout")
                    is_last_attempt = attempt == attempts
                    is_last_variant = idx == len(candidate_models) - 1

                    if is_timeout:
                        if is_last_attempt:
                            LOGGER.error("LLM timeout for model %s", model_name)
                            raise LLMTimeoutError("LLM request timed out") from exc
                        break
                    if is_last_attempt and is_last_variant:
                        LOGGER.error("LLM service failure for model %s", model_name)
                        raise LLMServiceError(
                            f"LLM service failure: {exc_name}"
                        ) from exc
                    if not is_last_variant:
                        continue
                    break

            if attempt < attempts:
                sleep_s = self.config.retry_policy.backoff_seconds * attempt
                time.sleep(sleep_s)
        if last_exc is not None:
            raise LLMServiceError(
                f"LLM service failure: {type(last_exc).__name__}"
            ) from last_exc
        raise LLMServiceError("Unknown LLM failure")

    @staticmethod
    def _parse_json_only(raw_text: str) -> Any:
        stripped = raw_text.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`").strip()
            if stripped.startswith("json"):
                stripped = stripped[4:].strip()
        return json.loads(stripped)

    def generate_messages(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
    ) -> str:
        return self._call_litellm_messages(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _call_litellm_messages(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
    ) -> str:
        candidate_models = self._model_variants(model)
        attempts = self.config.retry_policy.max_attempts
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            for idx, model_name in enumerate(candidate_models):
                self.last_model_used = model_name
                try:
                    payload = {
                        "model": model_name,
                        "messages": messages,
                        "api_base": self.config.ollama_base_url,
                        "api_key": self.config.litellm_api_key,
                        "custom_llm_provider": "openai",
                        "temperature": temperature,
                        "max_tokens": max_tokens
                        if max_tokens is not None
                        else self.config.max_tokens,
                        "timeout": self.config.timeout_seconds,
                    }
                    response = litellm.completion(**payload)
                    return response.choices[0].message.content
                except Exception as exc:
                    last_exc = exc
                    exc_name = type(exc).__name__
                    is_timeout = isinstance(
                        exc, TimeoutError
                    ) or exc_name.lower().startswith("timeout")
                    is_last_attempt = attempt == attempts
                    is_last_variant = idx == len(candidate_models) - 1

                    if is_timeout:
                        if is_last_attempt:
                            LOGGER.error("LLM timeout for model %s", model_name)
                            raise LLMTimeoutError("LLM request timed out") from exc
                        break
                    if is_last_attempt and is_last_variant:
                        LOGGER.error("LLM service failure for model %s", model_name)
                        raise LLMServiceError(
                            f"LLM service failure: {exc_name}"
                        ) from exc
                    if not is_last_variant:
                        continue
                    break

            if attempt < attempts:
                sleep_s = self.config.retry_policy.backoff_seconds * attempt
                time.sleep(sleep_s)

        if last_exc is not None:
            raise LLMServiceError(
                f"LLM service failure: {type(last_exc).__name__}"
            ) from last_exc
        raise LLMServiceError("Unknown LLM failure")

    def stream_messages(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
    ):
        payload = {
            "model": model,
            "messages": messages,
            "api_base": self.config.ollama_base_url,
            "api_key": self.config.litellm_api_key,
            "custom_llm_provider": "openai",
            "temperature": temperature,
            "max_tokens": max_tokens
            if max_tokens is not None
            else self.config.max_tokens,
            "timeout": self.config.timeout_seconds,
            "stream": True,
        }

        stream = litellm.completion(**payload)

        for chunk in stream:
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                yield content
