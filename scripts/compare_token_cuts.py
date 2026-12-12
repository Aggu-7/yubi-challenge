"""Tokens, requests, quality and human-review load for each token-saving option.

    python scripts/compare_token_cuts.py data/synthetic/test [config/default.yaml]

Tokens are counted with the o200k tokenizer on the exact prompts and outputs, not the
fake provider's chars/4 estimate. Quality comes from the offline fake judge, which decides
each rule independently, so packing cannot change it here; packed prompts still need a
live-model check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import median

from voiceaudit.config import load_config
from voiceaudit.eval.metrics import evaluate
from voiceaudit.pipeline import Pipeline, build_providers
from voiceaudit.policy import load_calls, load_labels, load_policy
from voiceaudit.preprocess.format import TokenCounter
from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider


class Meter(Provider):
    def __init__(self, inner: Provider, counter: TokenCounter, sink: list[int]) -> None:
        self.inner, self.counter, self.sink = inner, counter, sink
        self.name, self.model = inner.name, inner.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        resp = self.inner.complete(request)
        c = self.counter.count
        self.sink.append(c(request.system) + c(request.user) + c(resp.text))
        return resp


VARIANTS = {
    name: {"judging": {"pack_groups": pack}, "escalation": {"recheck_flagged_critical": recheck}}
    for name, pack, recheck in (
        ("before", False, True),
        ("pack_groups", True, True),
        ("no_recheck", False, False),
        ("both", True, False),
    )
}


def run(data: Path, base_cfg, overrides: dict) -> dict:
    raw = base_cfg.model_dump(mode="json")
    for section, values in overrides.items():
        raw[section] = {**raw.get(section, {}), **values}
    cfg = type(base_cfg).model_validate(raw)
    policy = load_policy()
    counter = TokenCounter()
    providers = build_providers(cfg)
    reports, per_call, reqs = [], [], []
    for call in load_calls(data / "calls"):
        sink: list[int] = []
        metered = {k: Meter(p, counter, sink) for k, p in providers.items()}
        reports.append(Pipeline(policy, cfg, providers=metered, counter=counter).audit(call))
        per_call.append(sum(sink))
        reqs.append(len(sink))
    res = evaluate(reports, load_labels(data / "labels.json"), policy).to_dict()
    crit = res["critical_release_gate"]
    n = len(reports)
    return {
        "median_tokens": median(per_call),
        "mean_tokens": round(sum(per_call) / n),
        "requests_per_call": round(sum(reqs) / n, 2),
        "precision": round(res["overall"]["precision"], 3),
        "recall": round(res["overall"]["recall"], 3),
        "f2": round(res["overall"]["f2"], 3),
        "critical_recall": round(crit["recall"], 3),
        "review_items_per_call": round(sum(len(r.review) for r in reports) / n, 3),
    }


def main() -> None:
    data = Path(sys.argv[1])
    base = load_config(Path(sys.argv[2])) if len(sys.argv) > 2 else load_config()
    out = {name: run(data, base, ov) for name, ov in VARIANTS.items()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
