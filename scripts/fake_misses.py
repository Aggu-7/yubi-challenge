"""List missed (call, rule) pairs with the labelled turn text. Dev/tune data only: never point at a test split."""
import json, sys
from pathlib import Path
from voiceaudit.policy import load_policy, load_calls
from voiceaudit.pipeline import Pipeline
from voiceaudit.config import load_config

d = Path(sys.argv[1]); rules = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
assert "test" not in d.parts and "synthetic_hard" not in d.parts, "never mine misses on a test split"
policy = load_policy(); pipe = Pipeline(policy, load_config())
labels = {l["call_id"]: l for l in json.loads((d / "labels.json").read_text(encoding="utf-8"))}
for call in load_calls(d / "calls"):
    rep = pipe.audit(call); flagged = {v.rule_id for v in rep.verdicts if v.verdict.value == "violated"}
    for v in labels[call.call_id]["violations"]:
        if v["rule_id"] not in flagged and (rules is None or v["rule_id"] in rules):
            t = v["turn_index"]; txt = call.turns[t].text if t is not None else "-"
            print(f"MISS {v['rule_id']} {call.call_id} dpd={call.metadata.dpd} t={t}: {txt}")
    for r in sorted(flagged - {v["rule_id"] for v in labels[call.call_id]["violations"]}):
        if rules is None or r in rules:
            q = next(x for x in rep.verdicts if x.rule_id == r)
            print(f"FP   {r} {call.call_id}: {(q.evidence[0].quote if q.evidence else q.rationale)[:120]}")
