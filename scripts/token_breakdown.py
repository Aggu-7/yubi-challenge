"""Where do a call's LLM tokens go? Runs the offline pipeline and splits every
judge request into system prompt / rules / call facts / transcript / output.

    python scripts/token_breakdown.py data/synthetic/test [config/default.yaml]
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from voiceaudit.config import load_config
from voiceaudit.pipeline import Pipeline, build_providers
from voiceaudit.policy import load_calls, load_policy
from voiceaudit.preprocess.format import TokenCounter
from voiceaudit.providers.base import LLMRequest, LLMResponse, Provider

PARTS = re.compile(r"^RULES TO CHECK.*?\n(?P<rules>.*?)\n\nCALL FACTS:\n(?P<facts>.*?)\n\nTRANSCRIPT.*?:\n"
                   r"(?P<transcript>.*?)\n\nReturn JSON(?P<schema>.*)$", re.S)


class Recorder(Provider):
    def __init__(self, inner: Provider, layer: str, log: list[dict], counter: TokenCounter) -> None:
        self.inner, self.layer, self.log, self.counter = inner, layer, log, counter
        self.name, self.model = inner.name, inner.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        resp = self.inner.complete(request)
        m = PARTS.match(request.user)
        c = self.counter.count
        row = {"layer": self.layer, "system": c(request.system), "output": c(resp.text)}
        if m:
            row.update(rules=c(m["rules"]), facts=c(m["facts"]), transcript=c(m["transcript"]),
                       schema=c(m["schema"]), n_rules=m["rules"].count("\n- ") + 1)
        self.log.append(row)
        return resp


def main() -> None:
    data = Path(sys.argv[1])
    cfg = load_config(Path(sys.argv[2])) if len(sys.argv) > 2 else load_config()
    policy = load_policy()
    counter = TokenCounter()
    providers = build_providers(cfg)
    per_call: list[dict] = []
    for call in load_calls(data / "calls"):
        log: list[dict] = []
        wrapped = {k: Recorder(p, k, log, counter) for k, p in providers.items()}
        report = Pipeline(policy, cfg, providers=wrapped, counter=counter).audit(call)
        totals = Counter()
        for row in log:
            for k in ("system", "rules", "facts", "transcript", "schema", "output"):
                totals[k] += row.get(k, 0)
        per_call.append({"call_id": call.call_id, "transcript_tokens": report.transcript_tokens,
                         "requests": len(log), "by_layer": Counter(r["layer"] for r in log),
                         "start": report.start_layer.value, **totals,
                         "total": sum(totals.values())})

    n = len(per_call)
    agg = Counter()
    for pc in per_call:
        agg.update({k: pc[k] for k in ("system", "rules", "facts", "transcript", "schema", "output")})
    total = sum(agg.values())
    layer_reqs = defaultdict(int)
    for pc in per_call:
        for k, v in pc["by_layer"].items():
            layer_reqs[k] += v
    out = {
        "calls": n,
        "median_transcript_tokens": median(pc["transcript_tokens"] for pc in per_call),
        "median_llm_tokens_per_call": median(pc["total"] for pc in per_call),
        "mean_llm_tokens_per_call": round(total / n),
        "mean_requests_per_call": round(sum(pc["requests"] for pc in per_call) / n, 2),
        "requests_per_call_by_layer": {k: round(v / n, 2) for k, v in sorted(layer_reqs.items())},
        "share_of_tokens": {k: round(v / total, 3) for k, v in agg.most_common()},
        "mean_tokens_by_part": {k: round(v / n) for k, v in agg.most_common()},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
