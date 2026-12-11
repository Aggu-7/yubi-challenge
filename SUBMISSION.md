**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/Aggu-7/yubi-challenge
**Target Commit Hash:** [fill at freeze]

## 1. Problem Definition
Audit every call of an autonomous collections voice bot (100k/day) against a 45-rule conduct policy (calling hours, threats, privacy, stage-gated legal steps). Each (call, rule) gets a verdict, evidence (exact quote + turn) and confidence. Any critical violation fails the call. Misses cost more than false alarms, so we optimise F2; release gate: critical recall ≥ 98%.

## 2. Solution Approach with usecase
1. Calls enter a Redis Streams queue; workers pull them.
2. Filler filter, then free Layer 0 code checks.
3. Token count picks the cheapest reliable LLM layer; one prompt per rule group.
4. Quotes are verified; uncertain, disagreeing or critical verdicts escalate.
5. Results feed a critical-first review queue and a dashboard.

Trade-offs: code wherever a rule is checkable; LLMs only for judgement. Routing is rule-based: no labels exist to train a router, and misroutes fail silently. Unresolved critical verdicts are held VIOLATED for a human.

## 3. User Interface Design
Offline HTML dashboard. **A. Bot behaviour** (no labels): violations per 1k by rule, safety-gate FAIL rate, layer split, review queue. **B. Checker quality** (labels): P/R/F2 breakdowns, release-gate badge, reliability curve.

## 4. System Architecture & Technical Approach
- **Score:** each (call, rule) gets a violation score s∈[0,1]: s<0.2 clean, s>0.8 violated, the band between escalates.
- **Layers:** L1 Llama 3.1 8B (local), L2/L3 gpt-oss-20b/120b (Groq). Critical rules at L3 use a 3-vote majority, with the vote share as confidence.
- **Routing:** cutoffs come from NoLiMa reliable-context results (8B ≈ 1K tokens; 70B/GPT-4o as gpt-oss stand-ins): ≤700 → L1, ≤1,500 → L2, else L3, chunk above 7,000. Token count sets only the minimum layer.
- **Layer 0:** policy-independent detectors mapped to rule IDs in YAML, plus English/Hindi number parsing for amounts and split PII.
- **Rate limits:** token buckets, daily budgets, Retry-After backoff.

## 5. Invariants, Concurrency & Edge Conditions
Tested (≈630 tests):
- **No call lost, none counted twice:** at-least-once delivery (lease heartbeat, reclaim) plus idempotent upserts gives exactly-once results. Under fault injection (30% failures, 6 seeds) every call is stored or dead-lettered, never both.
- **No silent pass:** malformed JSON → retry → escalate; fabricated quotes rejected.
- **Filler filter:** idempotent and never empties a turn. Turn indices, numbers, links and yes/no words are preserved (300 random cases plus every committed call).
- **Edge cases:** prompt injection, split PII, Hinglish, ASR noise, hard negatives (customer swears; legal mention at DPD 120), chunked calls.

## 6. Empirical Benchmarks & Performance Metrics
Environment: fake heuristic judge, Docker, 4 workers, laptop. Synthetic template data (assumed call mix, 130 wpm, 40% Hinglish); tuned on `tune/` only.

| held-out set | P | R | F2 | critical recall |
|---|---|---|---|---|
| Meridian test, 200 calls | 0.970 | 0.929 | 0.937 | 0.927 (FAIL) |
| Northwind, unseen policy, 60 | 1.000 | 0.750 | 0.789 | 0.900 |

- **Evidence:** the right turn 82/82. **Safety gate:** 195/200 correct, 0 false FAIL. **Calibration:** ECE 0.12.
- **Weak spots:** Hinglish F2 0.880 (English 0.963). Northwind misses are LLM-only rules the fake cannot judge; Layer 0 transferred with zero false positives.
- **Speed and cost:** 21.6 calls/s; p50 24 ms, p99 138 ms; starting layers L1 47% / L2 35% / L3 18%; median 9.2k LLM tokens per call.
- **Filler filter:** saves 1.1% of tokens (synthetic data has few disfluencies).
- **Not measured:** real-model quality; Ollama was not installed.

## 7. Trade-Off Analysis & Scalability Limits
- Per-group prompts are shorter but mean six requests per call; SQLite is zero-ops but a single writer.
- **The binding limit is quota:** 100k × 9k ≈ 0.9B tokens/day. Free Groq (≈200K/day, unverified) covers about 20 escalated calls a day.
- **At 10×:**
  - (1) Tokens: self-hosted vLLM with policy-prefix caching; skip irrelevant rule groups; learn "is L1 wrong?" from escalation logs.
  - (2) Review load: 0.45 items/call means 450k/day; review only disputed or low-confidence items and sample the rest.
  - (3) Storage: Postgres partitioned by day.
  - (4) Queue and GIL: shard streams by call-ID hash; worker processes with async I/O.

## 8. AI Assistance Audit Log
Claude Code (Claude Opus 5.5) drafted most code and tests; I directed and reviewed. 16 flaws are logged in `docs/ai_audit_log.md`, for example:
- **Queue race:** workers reclaimed messages from live workers, so a call could be both stored and dead-lettered. Caught by fault injection; fixed with a lease heartbeat, ownership checks, and never dead-lettering a stored call.
- **Number parser:** "₹33,200 pachpan din" was read as ₹33,255, causing 20 false amount flags on tune. Fixed, with regression tests.
