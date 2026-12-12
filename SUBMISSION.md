**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** AGRIM GUPTA
**Institution & Roll Identifier:** IIT DELHI | 2023MT10736
**GitHub Repository Link:** https://github.com/Aggu-7/yubi-challenge
**Target Commit Hash:** b8f2135a416319fad930889995ef5dc91b2c20f9

## 1. Problem Definition
Audit every call of an autonomous collections voice bot (100k/day) against a 45-rule conduct policy. Each (call, rule) gets a verdict, evidence (exact quote + turn) and confidence. Any critical violation fails the call. Misses cost more than false alarms: we optimise F2 and gate releases on critical recall ≥ 98%.

## 2. Solution Approach with usecase
1. A Redis Streams queue feeds workers.
2. Filler filter, then Layer 0 code checks.
3. Token count picks the cheapest reliable LLM layer; rule groups are packed into few prompts.
4. Quotes are verified; uncertain, disagreeing or critical verdicts escalate.
5. Results feed a critical-first review queue and dashboard.

Code where checkable, LLMs for judgement; rule-based routing (no training labels).

## 3. User Interface Design
HTML dashboard. **A. Bot behaviour** (no labels): violations per 1k by rule, safety-gate FAIL rate, layer split, review queue. **B. Checker quality** (labels): P/R/F2 breakdowns, release gate with CI, reliability and PR curves.

## 4. System Architecture & Technical Approach
- **Score:** violation s∈[0,1]: s<0.2 clean, s>0.8 violated, between escalates.
- **Layers:** L1 Llama 3.1 8B (local; gpt-oss-20b without a GPU), L2/L3 gpt-oss-20b/120b (Groq).
- **Recall-first:** one VIOLATED vote in three flags a critical rule; critical rules not confidently clean at L3 go to a human; live, LLM "clean" on critical rules below L3 escalates.
- **Routing:** cutoffs from NoLiMa reliable-context results (8B ≈ 1K tokens; 70B/GPT-4o as gpt-oss stand-ins): ≤700 → L1, ≤1,500 → L2, else L3, chunk above 7,000 (minimum layer).
- **Packing:** rule groups share requests up to each provider's per-request cap; verified critical flags skip the Layer 3 vote and go straight to a human.
- **Layer 0:** policy-independent detectors mapped to rule IDs; English/Hindi number parsing.
- **Rate limits:** token buckets; unretryable 429s fail fast to review.

## 5. Invariants, Concurrency & Edge Conditions
714 tests:
- **No call lost or double-counted:** at-least-once delivery with leases, idempotent upserts. Under 30% injected failures every call is stored or dead-lettered once.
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
| Hand-written samples, 12 (live Groq, before) | 0.613 | 0.864 | 0.798 | 0.941 [0.73, 0.99] |
| Same, packed + PIN fix | 0.833 | 0.909 | 0.893 | 1.000 [0.82, 1.00] |

- **Template overlap:** rewording cut fake-judge recall from 93% to 31%. All rows FAIL the gate.
- **Live:** packing cut tokens per call 12.9k → 5.4k and latency 62 → 34 s (p99 473 → 64 s); no false FAILs. The precision gain is mostly a "PIN code" wording fix made between runs.
- **Live paraphrases:** 120b caught 6/6 criticals on 5 hard calls; 20b confidently cleared 5/8 (veiled threats), hence that escalation (small sample).
- **Load test:** 100,000 calls, 8 workers, Redis: 82.6 calls/s (71× needed), p50 33 ms, p99 167 ms; 0 lost, 0 dead-lettered (fake judge).
- **Evidence:** right turn 82/82. **Hinglish** F2 0.880 vs English 0.963.

## 7. Trade-Off Analysis & Scalability Limits
- **The binding limit is LLM quota, not throughput.** Groq free tier (confirmed): 200K tokens/day per model ≈ 35 calls at 5.4k tokens. 100k calls ≈ 540M tokens/day.
- **Layer split** measured 44/36/19% vs planned 58/33/9%.
- **At 10×:**
  - (1) Tokens: self-hosted 8B (vLLM, prefix caching); large models only for flagged calls; audit a clean sample.
  - (2) Review: 0.35 escalations/call = 35k/day; review disputed items, sample the rest.
  - (3) Storage: Postgres partitioned by day (SQLite: single writer).
  - (4) Queue: shard streams by call-ID hash.

## 8. AI Assistance Audit Log
Claude Code (Opus 5.5) drafted most code and tests; I directed and reviewed. 27 flaws are logged in `docs/ai_audit_log.md`, for example:
- **Retrying the unretryable:** daily-quota and oversized Groq 429s were retried with backoff, freezing live runs for 45 minutes; Claude first blamed the wrong component.
