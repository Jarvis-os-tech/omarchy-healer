"""LangChain multi-provider router with NVIDIA NIM -> Multiple NVIDIA NIM Fallbacks -> Heuristic automatic failover."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from .config import HealerConfig
from .models import ProviderType

log = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from an LLM response string."""
    text = (raw_text or "").strip()
    if not text:
        return None
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class LLMFallbackRouter:
    """Routes LangChain prompts across NVIDIA NIM (Primary) -> Multiple NVIDIA NIM Fallbacks -> Heuristic."""
    def __init__(
        self,
        config: HealerConfig,
        custom_invokers: list[tuple[ProviderType, Any]] | None = None,
    ) -> None:
        self.config = config
        self._custom_invokers = custom_invokers

    def _build_chain(self) -> list[tuple[ProviderType, Any]]:
        if self._custom_invokers is not None:
            return list(self._custom_invokers)

        models: list[tuple[ProviderType, Any]] = []
        
        # Primary NVIDIA NIM
        if self.config.has_nvidia_nim():
            try:
                from langchain_openai import ChatOpenAI

                nvidia_llm = ChatOpenAI(
                    model=self.config.nvidia_model,
                    api_key=self.config.nvidia_api_key,
                    base_url=self.config.nvidia_base_url,
                    temperature=0,
                    max_tokens=500,
                    top_p=1.0,
                    timeout=10,
                    max_retries=0,
                )
                models.append(("nvidia_nim", nvidia_llm))
            except Exception as exc:
                log.warning("Failed to initialize NVIDIA NIM ChatOpenAI: %s", exc)

        # NVIDIA NIM Fallback models (multiple)
        if self.config.nvidia_fallback_models:
            for i, fallback_model in enumerate(self.config.nvidia_fallback_models):
                try:
                    from langchain_openai import ChatOpenAI

                    nvidia_fallback_llm = ChatOpenAI(
                        model=fallback_model,
                        api_key=self.config.nvidia_api_key,
                        base_url=self.config.nvidia_base_url,
                        temperature=0,
                        max_tokens=500,
                        top_p=1.0,
                        timeout=10,
                        max_retries=0,
                    )
                    models.append((f"nvidia_nim_fallback_{i+1}", nvidia_fallback_llm))
                except Exception as exc:
                    log.warning("Failed to initialize NVIDIA NIM Fallback %s: %s", fallback_model, exc)

        return models

    def invoke_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any] | None, ProviderType | None, list[str]]:
        """Invoke the first healthy LangChain chat model and parse its JSON response."""
        chain = self._build_chain()
        tried: list[str] = []

        for provider_name, model in chain:
            tried.append(provider_name)
            try:
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
                resp = model.invoke(messages)
                if resp is None or resp.content is None:
                    continue
                parsed = extract_json_object(resp.content)
                if parsed is not None:
                    return parsed, provider_name, tried
            except Exception as exc:
                log.warning("Provider %s failed: %s", provider_name, exc)
                continue

        return None, None, tried
