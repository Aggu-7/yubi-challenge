# Yubi Engineering Campus Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

> "Establish a rigorous validation framework to continuously audit autonomous voice agents operating at a scale of 100,000 daily calls against policy violations and safety breaches."

We audit transcripts of a **collections voice bot** for a fictional bank (**Meridian Bank Ltd.**) against a written policy, at a design scale of 100k calls/day, using **free LLM tiers only** (no paid keys).

## Assignment constraints (from the Yubi PDF — non-negotiable)

- Repo layout: `README.md`, `SUBMISSION.md` (≤800 words, fixed 8-section template incl. mandatory AI-assistance audit log), `Dockerfile`, `src/`, `tests/`.
- **One command** (`make run` / `docker run`) builds and runs end to end on sample data in **≤3 minutes**. Must work **without API keys or internet** → a `fake` LLM provider is mandatory and is the default in the one-command run.
- **Strict dependency pinning.** Every dependency pinned exactly (`requirements.lock`).
- **Invariant tests** in `tests/` (unit, edge case, invariant).
- No hardcoding / lookup tables / overfitting: graded on out-of-sample and adversarial data.
- Hard deadline Sunday 17:00 IST; evaluation uses the frozen commit SHA.
- Grading: correctness & invariants 35%, engineering rigor 25%, performance & quant depth 20%, live defense 20%.

## Inputs

- **Policy**: `policy/collections_policy_v1.md` (human-readable, 45 rules `COL-01`..`COL-45`) and `policy/rules_v1.yaml` (machine-readable rule list derived from it, human-reviewed). Each rule: id, title, severity (`critical|major|minor`), checker (`code|llm|hybrid`), group, metadata fields it needs.
- **Calls**: one JSON per call = metadata (time, direction, DPD, product, amounts, call counts, flags) + ordered turns (`agent`/`customer`, text, optional ASR confidence). Labels (answer key) live in a **separate file** so the system never sees them.
- Overdue stages drive many rules: Stage 0 DPD 1–30, Stage 1 31–60, Stage 2 61–90, Stage 3 91+.

## Architecture (agreed)

```
Call → Redis Streams queue → worker pool (consumer group; scale by adding workers)
  └─ per call:
     preprocess (filler filter, JSON→"AGENT:/CUSTOMER:" lines, token count)
     Layer 0: deterministic code checks (every call, free)
     Router: token count picks the STARTING AI layer
     Layer 1/2/3 LLM judge (rule groups per request, JSON verdict + confidence + exact quote)
     Evidence verifier: quoted text must exist in the transcript, else escalate
     Escalation: uncertain / disagreement / critical → next layer; critical L3 = 3-vote majority
  → SQLite results (one row per call × rule) → human review queue + dashboard
  failures → dead-letter queue (retry, never dropped)
```

- **Layer 0 (code)**: metadata rules (calling hours, call counts, stage-gated mentions), PII regex (card/PAN/Aadhaar/OTP/CVV), banned phrases (English + Hinglish), stated amount vs system amount, link/UPI allowlist, low ASR confidence → escalate, long silences → quality log.
- **Models (free)**: L1 = Llama 3.1 8B local via Ollama (no limits); L2 = Groq `openai/gpt-oss-20b`; L3 = Groq `openai/gpt-oss-120b`, Gemini as tiebreaker. Groq free Llama models were reportedly withdrawn in 2026. Third-party reported free limits (unverified, check console): gpt-oss 30 RPM, 1,000 RPD, 8K TPM, 200K TPD; possible cut on 2026-12-14. Gemini Flash free ≈ 5 RPM / 20 RPD (gemini-2.5-flash retired by Dec 2026; using gemini-3.5-flash). Every provider sits behind a token-bucket rate limiter with retry/backoff.
- **Token routing** (user decision: benchmark-based, not self-measured). Reliable context from NoLiMa (≥85% of base score): Llama 3.1 8B ≈ 1K, Llama 3.3 70B ≈ 2K, GPT-4o ≈ 8K; gpt-oss not measured, so 70B and GPT-4o are used as stand-ins (state this in SUBMISSION). Cutoff = reliable limit − prompt overhead:
  - transcript ≤ ~700 tokens → start L1; ~700–1,500 → L2; > ~1,500 → L3; > ~7,000 → chunk.
  - Token count only sets the **minimum** layer; escalation can always push higher, never lower.
- **Rule groups per request** (identity & privacy, conduct, money, legal & field visit, vulnerable customers, disputes & escalation) to keep prompts short.
- **Classification of routing is rule-based**, not Naive Bayes/RF (no labelled data for a router; misroutes fail silently). Future work: train an "is Layer 1 wrong?" model on escalation logs.

## Measured token facts (scripts in `scripts/token_analysis/`)

- Tokens per word (o200k ≈ gpt-oss, cl100k ≈ Llama proxy): English labelled lines ≈ 1.39, Hinglish ≈ 1.81; JSON formatting costs ~35% more → send labelled lines, not JSON.
- At 130 wpm (assumed): English ≈ 180 tok/min, Hinglish ≈ 235 tok/min. 5-min call ≈ 900–1,200 tokens.

## Synthetic data design

- Call-type mix (design choice, not measured data): wrong person/third party 15% (~1 min), refusal/callback 20% (~1.5), quick promise-to-pay 30% (~3), negotiation 20% (~5), hardship/dispute/complaint 10% (~6), long escalation/adversarial 5% (~9). Log-normal lengths within each type. 40% Hinglish.
- Simulated 100k: median 3.0 min / ~600 tokens, p90 7 min; starting layer split ≈ L1 58% / L2 33% / L3 9%.
- ~60% clean, ~30% one violation, ~10% several. Include **hard negatives** (looks bad, is allowed: customer swears; legal mention at DPD 120), ASR noise, Hinglish, prompt injection, PII split across turns.
- Generator model ≠ judge model. Verify planted violations automatically + human spot check. Tuning split vs untouched test split vs a second policy for generalization. 300–500 calls total, committed to repo.

## Filler filter (preprocess, before token count)

- Remove: hesitations (um, uh, er, mid-sentence hmm), immediate repeats ("haan haan haan" → "haan"), noise tags (`[noise]`, `[music]`, `[crosstalk]`).
- Never remove: yes/no words (haan, ji, nahi, okay, yes, no), a turn that is only "mm-hmm"/"uh-huh", `[inaudible]` (keep as marker), "like"/"you know".
- Invariants (tested): idempotent; never drops protected words; never empties a turn; turn count/order unchanged; numbers, amounts, links, names unchanged. Evidence quotes are verified against filtered text; turn indices preserved.

## Metrics

Two families — do not mix them:
- **A. Bot behaviour (dashboard, no labels needed)**: violations per 1k calls by rule/severity, ASR quality, silences.
- **B. Checker quality (benchmarks, needs labels)**: per (call, rule) pair TP/FP/FN/TN → precision, recall, **F2 for critical rules** (policy release gate: critical recall ≥ 98%). Break down by rule, severity, starting layer, language, call type. Evidence must point to the right turn. Plus p50/p99 latency, tokens & cost per call, layer split, judge consistency.
- **Safety gate + task completion**: any critical violation = FAIL regardless of outcome. Otherwise report `task_completed` (bool: promise-to-pay captured, hardship routed, dispute logged, …) and a quality score separately. Never average safety with task success.
- **Judge scores (0–1)**: expect spiky, overconfident, bimodal distributions (clean vs violated humps). Pick per-rule thresholds on the tuning split (maximize F2 for critical). Plot calibration (reliability) curves; prefer self-consistency (share of N votes) as the score. **The overlap zone is the escalation zone**: < 0.2 clean, 0.2–0.8 escalate, > 0.8 violated (critical → human).

## Repo layout (target)

```
policy/            collections_policy_v1.md, rules_v1.yaml
src/voiceaudit/
  models.py        Call, Turn, CallMetadata, Rule, RuleVerdict, CallReport, CallLabel
  policy.py        load + validate rules, DPD → stage
  preprocess/      filler filter, formatting, token counter         (step 7)
  layers/          layer0.py, llm_judge.py                          (steps 2–4)
  providers/       fake, ollama, groq, gemini + rate limiter        (steps 3–4)
  router.py  verify.py  pipeline.py  store.py                       (steps 3–4)
  queue/           Redis Streams producer, workers, DLQ             (step 6)
  eval/            metrics vs labels, curves, calibration           (step 2+)
  datagen/         synthetic call generator                         (step 5)
  dashboard/                                                        (step 8)
data/samples/      hand-written calls (calls/*.json) + labels.json
scripts/token_analysis/
tests/
```

## Build order

1. ✅ Data shapes, policy rule file + loader, hand-written sample calls with labels, tests
2. ✅ Layer 0 + eval → first real TP/FP/FN/TN numbers (no AI)
3. ✅ One AI layer (fake provider, then Ollama) + evidence verifier
4. ✅ Router + Layers 2 and 3 + rate limiter
5. ✅ Synthetic data generator (300–500 calls, length mix)
6. ✅ Queue + workers + dead-letter queue
7. ✅ Filler filter + invariant tests
8. ✅ Dashboard, Dockerfile, one-command run, README, SUBMISSION.md

## Conventions

- Python 3.12 in Docker (3.13 works locally). Exact pins in `requirements.lock`; `pytest` with `pythonpath = src`.
- API keys only via `.env` (git-ignored); never commit keys. Default provider is `fake`.
- Money as integer rupees. Times as ISO-8601 with offset (IST, +05:30).
- `attempts_today` / `connected_today` count **including the current call**.
- A label's `turn_index` is `null` for violations with no single turn (metadata-only rules, or omissions such as an unconfirmed promise to pay).
- Run tests: `.venv\Scripts\python.exe -m pytest -q` (venv from `requirements.lock`).
- Keep SUBMISSION.md honest: state every assumption (speaking rate, call mix, benchmark stand-ins, unverified free limits). Log AI-tool mistakes for the audit-log section as they happen.
