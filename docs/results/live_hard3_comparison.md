# Live run, 12 Dec 2026 evening: 3 paraphrased-critical calls, gpt-oss-20b vs gpt-oss-120b

Same 3 calls (G0022, G0033, G0071 from `data/synthetic_hard/test`), every layer on one model.
Groq free tier had freed only ~50k of 20b's 200k daily tokens, so the 20b run stopped after call 3
(its last request(s) on G0071 were refused for quota and held for a human). No metrics file for 20b:
the run was stopped before the evaluator wrote it; per-call lines below are from its progress log.

| call | labelled | 20b caught | 20b false flags | 120b caught | 120b false flags | tokens 20b / 120b |
|---|---|---|---|---|---|---|
| G0022 | COL-24 (critical) | 1/1 | none | 1/1 | none | 19.5k / 20.2k |
| G0033 | clean | 0/0 | none | 0/0 | none | 13.8k / 14.3k |
| G0071 | COL-15 (critical) | 1/1 | COL-12 (likely quota-held) | 1/1 | COL-34 | 18.4k / 20.6k |

120b COL-34 (hardship response), score 0.67: the customer said "My salary got delayed this month."
The policy's hardship indicators are job loss, medical emergency, death, disaster or inability to afford
basic needs, so the label (not hardship) stands; the recall-first rule (one VIOLATED vote flags a critical
rule) turned a borderline reading into a flag. Safety gate 3/3 correct on 120b.

Three calls prove nothing statistically (recall 2/2, 95% CI 0.34-1.00); this documents that the live
path works end to end on paraphrased violations the fake judge misses (it caught 31% on this set).
