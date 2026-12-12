**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/Aggu-7/yubi-challenge
**Target Commit Hash:** [fill at freeze]

## 1. Problem Definition
Audit every call of an autonomous collections voice bot (100k/day) against a 45-rule conduct policy (calling hours, threats, privacy, stage-gated legal steps). Each (call, rule) gets a verdict, evidence (exact quote + turn) and confidence. Any critical violation fails the call. Misses cost more than false alarms: we optimise F2 and gate releases on critical recall ≥ 98%.

## 2. Solution Approach with usecase
1. Calls enter a Redis Streams queue; workers pull them.
2. Filler filter, then free Layer 0 code checks.
3. Token count picks the cheapest reliable LLM layer; one prompt per rule group.
4. Quotes are verified; uncertain, disagreeing or critical verdicts escalate.
5. Results feed a critical-first review queue and a dashboard.

Code where rules are checkable, LLMs only for judgement; routing is rule-based (no labels to train a router).

## 3. User Interface Design
Offline HTML dashboard. **A. Bot behaviour** (no labels): violations per 1k by rule, safety-gate FAIL rate, layer split, review queue. **B. Checker quality** (labels): P/R/F2 breakdowns, release gate with CI, reliability and PR curves.

## 4. System Architecture & Technical Approach
- **Score:** violation score s∈[0,1]: s<0.2 clean, s>0.8 violated, between escalates.
- **Layers:** L1 Llama 3.1 8B (local; gpt-oss-20b without a GPU), L2/L3 gpt-oss-20b/120b (Groq).
- **Recall-first:** one VIOLATED vote in three flags a critical rule; critical rules not confidently clean at L3 go to a human; tuned per-rule thresholds can only tighten.
- **Routing:** cutoffs from NoLiMa reliable-context results (8B ≈ 1K tokens; 70B/GPT-4o as gpt-oss stand-ins): ≤700 → L1, ≤1,500 → L2, else L3, chunk above 7,000. Token count sets only the minimum layer.
- **Layer 0:** policy-independent detectors mapped to rule IDs; English/Hindi number parsing.
- **Rate limits:** token buckets; daily-quota and oversized requests fail fast to review instead of retrying.

## 5. Invariants, Concurrency & Edge Conditions
698 tests:
- **No call lost or double-counted:** at-least-once delivery (lease heartbeat, reclaim) plus idempotent upserts. Under 30% injected failures every call is stored or dead-lettered, never both.
- **No silent pass:** malformed JSON escalates; fabricated quotes are rejected.
- **Filler filter:** idempotent; never empties a turn; preserves turn indices, numbers, links, yes/no words.
- **Edge cases:** prompt injection, split PII, Hinglish, ASR noise, hard negatives, chunked calls.

## 6. Empirical Benchmarks & Performance Metrics
Synthetic template data (assumed call mix, 130 wpm, 40% Hinglish); tuned on `tune/` only. Gate uses the 95% Wilson lower bound: proving 98% needs ≥189 critical violations with zero misses.

| set (judge) | P | R | F2 | critical recall [95% CI] |
|---|---|---|---|---|
| Meridian test, 200 (fake) | 0.970 | 0.929 | 0.937 | 0.927 [0.86, 0.96] |
| Paraphrased criticals, 200 (fake) | 0.860 | 0.309 | 0.355 | 0.309 [0.26, 0.37] |
| Northwind, unseen policy, 60 (fake) | 1.000 | 0.750 | 0.789 | 0.900 [0.70, 0.97] |
| Hand-written samples, 12 (live Groq) | 0.613 | 0.864 | 0.798 | 0.941 [0.73, 0.99] |

- **Template overlap:** rewording cut fake-judge recall from 93% to 31%; template scores overstate understanding. All rows FAIL the gate.
- **Live:** zero missed FAILs; 7 of 12 false positives were one policy ambiguity (postal "PIN code"), since fixed. ≈62 s and ≈13k tokens per call.
- **Load test:** 100,000 calls, 8 workers, Redis: 82.6 calls/s (71× a 100k/day load), p50 33 ms, p99 167 ms; 0 lost, 0 dead-lettered. LLM inference excluded (fake judge).
- **Evidence:** right turn 82/82. **Calibration:** ECE 0.12. **Hinglish** F2 0.880 vs English 0.963.

## 7. Trade-Off Analysis & Scalability Limits
- **The binding limit is LLM quota, not throughput.** Groq free tier (confirmed): 200K tokens/day per model ≈ 8–15 calls. 100k × ≈15k tokens ≈ 1.5B tokens/day.
- **Layer split** measured 44/36/19% vs planned 58/33/9%: costlier than estimated.
- **At 10×:**
  - (1) Tokens: one combined prompt per short call on self-hosted 8B (vLLM, prefix caching); large models only for flagged calls; re-audit a random clean sample.
  - (2) Review: 0.35 escalations/call = 35k/day; review disputed items, sample the rest.
  - (3) Storage: Postgres partitioned by day (SQLite allows one writer).
  - (4) Queue: shard streams by call-ID hash.

## 8. AI Assistance Audit Log
Claude Code (Claude Opus 5.5) drafted most code and tests; I directed and reviewed. 22 flaws are logged in `docs/ai_audit_log.md`, for example:
- **Queue race:** a call could be both stored and dead-lettered; caught by fault injection, fixed with a lease heartbeat.
- **Retrying the unretryable:** daily-quota and oversized Groq 429s were retried with backoff, freezing live runs for 45 minutes; Claude first blamed the wrong component.
