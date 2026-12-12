"""Pipeline configuration (routing cutoffs, escalation band, per-layer providers, rate limits)."""

from __future__ import annotations

from typing import Literal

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
    # Recall-first rules for CRITICAL rules (a miss costs more than a false alarm):
    # - critical_low: a critical rule counts as clean only if its violation score is below this
    #   (default = low). Per-rule values in rule_low override it; they come from
    #   `python -m voiceaudit.eval ... --target-recall 0.98` on the tune split.
    # - critical_ok_vote: "unanimous" = at Layer 3 one VIOLATED vote is enough to flag the rule;
    #   "majority" = plain majority.
    # A critical rule that reaches Layer 3 and is still not confidently clean is held as
    # VIOLATED for human review; it is never passed silently.
    critical_low: float | None = Field(None, ge=0, le=1)
    rule_low: dict[str, float] = {}
    critical_ok_vote: Literal["unanimous", "majority"] = "unanimous"
    # True: a critical rule confidently flagged below Layer 3 (evidence verified) still goes up for the
    # Layer 3 vote. False: it is final where it was found and goes straight to mandatory human review,
    # saving the vote tokens; the human, not the vote, confirms it. Votes can never clear a miss,
    # only a false alarm, so recall is unchanged; false alarms reach the human instead of the vote.
    recheck_flagged_critical: bool = True
    # True: a critical rule judged OK below Layer 3 is not final; it goes up to Layer 3 (the strongest
    # model, with the vote). Escalation on confidence alone cannot catch a model that is confidently
    # wrong: live, gpt-oss-20b cleared 5 of 8 paraphrased critical violations at score < 0.2 that
    # gpt-oss-120b caught. Costs Layer 3 tokens on every call with an LLM-judged critical rule.
    escalate_critical_ok: bool = False

    @model_validator(mode="after")
    def _band(self) -> EscalationCfg:
        lows = [self.low] + ([self.critical_low] if self.critical_low is not None else []) + list(self.rule_low.values())
        if any(not 0 <= x <= self.high for x in lows):
            raise ValueError("escalation low thresholds must be within [0, high]")
        return self

    def low_for(self, rule_id: str, critical: bool) -> float:
        if rule_id in self.rule_low:
            return self.rule_low[rule_id]
        if critical and self.critical_low is not None:
            return self.critical_low
        return self.low


class Preprocess(_M):
    # drop hesitations, immediate repeats and noise tags before counting tokens (preprocess/filler.py)
    filler_filter: bool = True


class Judging(_M):
    # True: pending rule groups are merged into as few requests per layer (and per vote) as fit the
    # provider's per-request token cap, so the transcript is sent once or twice instead of once per
    # group (it was ~62% of all LLM tokens). No cap (fake, Ollama) = one request.
    pack_groups: bool = False
    # True: a layer whose provider and model are the same as the next layer's is skipped (calls that
    # would start there, and rules escalating into it, go straight to the higher layer). Asking the
    # same model twice only spends quota; the top layer adds the vote. Only applies when both layers
    # name a model, so the offline fake provider, which simulates distinct layers, is unaffected.
    skip_same_model_layers: bool = False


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
    judging: Judging = Judging()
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
