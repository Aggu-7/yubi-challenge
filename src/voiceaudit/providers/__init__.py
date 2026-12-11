"""LLM providers behind one interface. `fake` is the default and needs nothing."""

from __future__ import annotations

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, RateLimitError


def get_provider(name: str = "fake", model: str | None = None, **kwargs) -> Provider:
    name = name.lower()
    model_kw = {"model": model} if model else {}
    if name == "fake":
        from voiceaudit.providers.fake import FakeProvider

        return FakeProvider(**model_kw, **kwargs)
    if name == "ollama":
        from voiceaudit.providers.ollama import OllamaProvider

        return OllamaProvider(**model_kw, **kwargs)
    if name in ("groq", "gemini"):
        from voiceaudit.config import load_env

        load_env()
        if name == "groq":
            from voiceaudit.providers.groq import GroqProvider

            return GroqProvider(**model_kw, **kwargs)
        from voiceaudit.providers.gemini import GeminiProvider

        return GeminiProvider(**model_kw, **kwargs)
    raise ValueError(f"unknown provider {name!r}")


__all__ = ["LLMRequest", "LLMResponse", "Provider", "ProviderError", "RateLimitError", "get_provider"]
