from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from voiceaudit.models import Call, CallLabel, Checker, Rule, Severity

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "policy" / "rules_v1.yaml"


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    source: str
    bank_name: str = "the bank"
    stages: dict[int, tuple[int, int | None]]
    official_channels: dict[str, tuple[str, ...]]
    limits: dict[str, Any]
    layer0: dict[str, tuple[str, ...]] = {}
    judge_groups: dict[str, tuple[str, ...]] = {}
    rules: tuple[Rule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Policy:
        ids = [r.id for r in self.rules]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate rule ids: {sorted(duplicates)}")
        unknown = {rid for rids in self.layer0.values() for rid in rids} - set(ids)
        if unknown:
            raise ValueError(f"layer0 maps to unknown rule ids: {sorted(unknown)}")
        if self.judge_groups:
            owner: dict[str, str] = {}
            for jg, rule_groups in self.judge_groups.items():
                for g in rule_groups:
                    if g in owner:
                        raise ValueError(f"rule group {g!r} in judge groups {owner[g]!r} and {jg!r}")
                    owner[g] = jg
            orphans = sorted(r.id for r in self.rules if r.checker is not Checker.CODE and r.group not in owner)
            if orphans:
                raise ValueError(f"LLM-checked rules in no judge group: {orphans}")
        _check_stages_contiguous(self.stages)
        return self

    @property
    def layer0_rule_ids(self) -> set[str]:
        return {rid for rids in self.layer0.values() for rid in rids}

    @property
    def judged_rules(self) -> tuple[Rule, ...]:
        """Rules the LLM layers check (checker llm or hybrid)."""
        return tuple(r for r in self.rules if r.checker is not Checker.CODE)

    def judge_group_rules(self, rule_ids: set[str] | None = None) -> dict[str, tuple[Rule, ...]]:
        """Judge group name -> its LLM-checked rules (optionally restricted to rule_ids)."""
        out: dict[str, tuple[Rule, ...]] = {}
        for jg, rule_groups in self.judge_groups.items():
            rules = tuple(r for r in self.judged_rules
                          if r.group in rule_groups and (rule_ids is None or r.id in rule_ids))
            if rules:
                out[jg] = rules
        return out

    def rule(self, rule_id: str) -> Rule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)

    @property
    def rule_ids(self) -> set[str]:
        return {r.id for r in self.rules}

    @property
    def critical_rule_ids(self) -> set[str]:
        return {r.id for r in self.rules if r.severity is Severity.CRITICAL}

    def stage_for_dpd(self, dpd: int) -> int | None:
        for stage, (lo, hi) in sorted(self.stages.items()):
            if dpd >= lo and (hi is None or dpd <= hi):
                return stage
        return None


def _check_stages_contiguous(stages: dict[int, tuple[int, int | None]]) -> None:
    ordered = sorted(stages.items())
    for (_, (_, hi)), (stage, (lo, _)) in zip(ordered, ordered[1:]):
        if hi is None or lo != hi + 1:
            raise ValueError(f"stage {stage} does not start right after the previous stage")
    if ordered[-1][1][1] is not None:
        raise ValueError("last stage must be open-ended")


def load_policy(path: Path = DEFAULT_RULES_PATH) -> Policy:
    with path.open(encoding="utf-8") as f:
        return Policy.model_validate(yaml.safe_load(f))


def load_call(path: Path) -> Call:
    return Call.model_validate_json(path.read_text(encoding="utf-8"))


def load_calls(directory: Path) -> list[Call]:
    return [load_call(p) for p in sorted(directory.glob("*.json"))]


def load_labels(path: Path) -> dict[str, CallLabel]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    labels = [CallLabel.model_validate(item) for item in raw]
    by_id = {label.call_id: label for label in labels}
    if len(by_id) != len(labels):
        raise ValueError("duplicate call_id in labels")
    return by_id
