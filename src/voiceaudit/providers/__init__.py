"""LLM providers behind one interface. `fake` is the default and needs nothing."""

from __future__ import annotations

from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider, ProviderError, RateLimitError


def get_provider(name: str = "fake", model: str | None = None, **kwargs) -> Provider:
    name = name.lower()
    if name == "fake":
        from voiceaudit.providers.fake import FakeProvider

        return FakeProvider(**({"model": model} if model else {}), **kwargs)
    if name == "ollama":
        from voiceaudit.providers.ollama import OllamaProvider

        return OllamaProvider(**({"model": model} if model else {}), **kwargs)
    raise ValueError(f"unknown provider {name!r}")


__all__ = ["LLMRequest", "LLMResponse", "Provider", "ProviderError", "RateLimitError", "get_provider"]
