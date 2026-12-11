"""Pipeline configuration (routing cutoffs, escalation band, per-layer providers, rate limits)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from voiceaudit.policy import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Routing(_M):
    l1_max_tokens: int = Field(700, gt=0)
    l2_max_tokens: int = Field(1500, gt=0)
    chunk_above_tokens: int = Field(7000, gt=0)
    chunk_tokens: int = Field(3000, gt=0)
    chunk_overlap_turns: int = Field(2, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Routing:
        if not self.l1_max_tokens < self.l2_max_tokens < self.chunk_above_tokens:
            raise ValueError("need l1_max_tokens < l2_max_tokens < chunk_above_tokens")
        return self


class EscalationCfg(_M):
    low: float = Field(0.2, ge=0, le=1)
    high: float = Field(0.8, ge=0, le=1)
    critical_votes: int = Field(3, ge=1)
    vote_temperature: float = Field(0.7, ge=0)

    @model_validator(mode="after")
    def _band(self) -> EscalationCfg:
        if self.low > self.high:
            raise ValueError("escalation low must be <= high")
        return self


class Preprocess(_M):
    # drop hesitations, immediate repeats and noise tags before counting tokens (preprocess/filler.py)
    filler_filter: bool = True


class LayerProvider(_M):
    provider: str = "fake"
    model: str | None = None


class RateLimitCfg(_M):
    rpm: int | None = None
    rpd: int | None = None
    tpm: int | None = None
    tpd: int | None = None


class PipelineConfig(_M):
    routing: Routing = Routing()
    preprocess: Preprocess = Preprocess()
    escalation: EscalationCfg = EscalationCfg()
    layers: dict[str, LayerProvider] = Field(default_factory=lambda: {
        k: LayerProvider() for k in ("layer1", "layer2", "layer3", "tiebreaker")})
    rate_limits: dict[str, RateLimitCfg] = {}

    @model_validator(mode="after")
    def _layers(self) -> PipelineConfig:
        missing = {"layer1", "layer2", "layer3"} - set(self.layers)
        if missing:
            raise ValueError(f"config missing layers: {sorted(missing)}")
        return self


def load_config(path: Path | None = None) -> PipelineConfig:
    path = path or Path(os.environ.get("VOICEAUDIT_CONFIG", DEFAULT_CONFIG_PATH))
    with Path(path).open(encoding="utf-8") as f:
        return PipelineConfig.model_validate(yaml.safe_load(f) or {})


def load_env(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines; never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
