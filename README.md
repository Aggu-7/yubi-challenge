# voiceaudit: policy and safety auditor for collections voice-bot calls

Yubi Engineering Campus Challenge, **Problem 4: AI Voice Agent Safety & Invariant Verification**.

The system audits transcripts of a debt-collection voice bot for a fictional lender (Meridian Bank Ltd.)
against a written 45-rule conduct policy (`policy/collections_policy_v1.md`). It is designed for 100,000
calls a day on free LLM tiers. Every call gets a verdict per rule with evidence (an exact quote and its
turn), a safety gate (any critical violation means FAIL), and a place in a human review queue when needed.

## One command

```bash
make run
```

This builds the Docker image and runs the full pipeline on the bundled data. It needs no API keys and no
internet at runtime: the default config uses a deterministic `fake` LLM provider, and the tokenizer is
cached into the image at build time. It takes about 20–50 s to build and about 30 s to run (checked on a fresh clone).

Without `make` (for example on Windows):

```bash
docker build -t voiceaudit .
docker run --rm -v "$PWD/out:/app/out" voiceaudit
```

Without Docker (Python 3.12+):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
.venv/bin/python -m voiceaudit run                 # Windows: .venv\Scripts\python
```

The run audits four suites:

| suite | data | policy | purpose |
|---|---|---|---|
| `samples` | 12 hand-written calls | Meridian v1 | readable examples, incl. hard negatives |
| `meridian_test` | 200 synthetic calls, held out | Meridian v1 | the untouched evaluation split |
| `meridian_hard` | 200 synthetic calls, held out | Meridian v1 | critical violations reworded away from the templates |
| `northwind_v2` | 60 synthetic calls | Northwind v2 (12 rules) | generalisation to a policy the code was not built against |

Each suite writes `out/<suite>/dashboard.html` (open it in a browser), `metrics.json`, `results.db`
(SQLite, one row per call × rule), plus `out/run_summary.json`.

## Architecture

```
calls (JSON) ──► queue: Redis Streams consumer group (or in-memory) ──► worker pool
                                                                         │
   per call ┌────────────────────────────────────────────────────────────┘
            ▼
   1 preprocess   filler filter (um/uh, repeats, [noise]) → "[i] AGENT: …" lines → token count
   2 Layer 0      deterministic code checks on every call: calling hours, attempt limits, stage-gated
                  threats (legal/field visit/bureau before allowed DPD), PII read-out (incl. split across
                  turns), OTP/CVV requests, banned phrases (EN + Hinglish), stated vs system amount,
                  link/UPI/phone allowlist, low ASR confidence
   3 router       token count picks the MINIMUM starting layer: ≤700 → L1, ≤1,500 → L2, else L3; >7,000 → chunk
   4 LLM judges   6 rule groups packed into as few requests as fit the provider's cap; strict JSON verdict + confidence + quote
                  L1 Llama 3.1 8B (Ollama, local) · L2 gpt-oss-20b (Groq) · L3 gpt-oss-120b (Groq)
   5 verifier     the quote must exist in that turn of the transcript, else the verdict escalates
   6 escalation   undecided / score in 0.2–0.8 / disagrees with Layer 0 / critical below L3 → next layer;
                  critical at L3 = 3 votes, one VIOLATED flags it; a critical flagged with a verified quote skips
                  the vote and goes straight to a human; unresolved critical → held VIOLATED + human
            ▼
   SQLite results (idempotent upsert) ──► human review queue ──► dashboard
   failures ──► retried by reclaim, then dead-letter stream (never dropped)
```

Key properties, each covered by tests in `tests/`:

- **No call lost, none counted twice.** Delivery is at-least-once (pending entries, reclaim with
  `XAUTOCLAIM`, a lease heartbeat while auditing). Results are exactly-once because the store upserts
  on `(call_id, rule_id, policy_version)`. Every call ends up stored or in the DLQ; never both, never neither.
- **Fail-safe, never a silent pass.** Malformed model output is retried once, then escalated. A fabricated
  quote escalates. A critical rule the top layer cannot settle is held as VIOLATED and sent to a human.
- **Token count only raises the starting layer.** Escalation can go higher, never lower.
- **Labels are never read by the auditor**, only by `eval/`.

## Repository layout

```
policy/            Meridian policy (md + rules_v1.yaml: severity, checker, group, Layer 0 concept map)
                   Northwind policy v2 (second policy for generalisation)
config/            default.yaml (all fake, offline) · live.yaml (Ollama + Groq + Gemini)
src/voiceaudit/
  models.py policy.py config.py       data shapes, policy loader and validation, pipeline config
  preprocess/      filler.py (filler filter) · format.py (transcript lines, tokens) · numbers.py (EN/Hindi numbers)
  layers/          layer0.py (code checks) · llm_judge.py (prompting, JSON parsing, evidence)
  providers/       fake · ollama · groq · gemini · ratelimit.py (token buckets, daily budgets, 429 backoff)
  router.py verify.py pipeline.py store.py
  queue/           backend.py (Memory + Redis Streams) · worker.py (workers, lease, DLQ, pool)
  eval/            metrics.py (TP/FP/FN/TN, P/R/F2, gates) · analysis.py (latency, calibration, thresholds)
  datagen/         synthetic call generator (template-based; not the judge model)
  dashboard/       static HTML report
data/samples/      12 hand-written calls + labels.json
data/synthetic/    400 generated calls: tune/ (for development) and test/ (held out)
data/synthetic_v2/ 60 calls under the Northwind policy
data/synthetic_dev/ 200 calls with independently written paraphrases (phrases_dev.py): the tuning set for indirect wording
data/synthetic_hard/ 200 held-out paraphrased criticals (phrases_holdout.py): measured, never tuned on
scripts/token_analysis/   tokens-per-word measurements behind the routing cutoffs
docs/ai_audit_log.md      every AI-tool mistake found during the build
tests/             unit, edge-case and invariant tests (762)
```

## Other commands

```bash
make test                     # pytest (also: make test-docker)
make eval                     # metrics table on the held-out test split
make bench                    # filler-filter token benchmark
make redis-run                # the same run through a real Redis server (Docker)
python -m voiceaudit.eval data/synthetic/tune --mode layer0        # Layer 0 alone
python -m voiceaudit.queue run data/synthetic/test --workers 8     # queue only, prints throughput
python -m voiceaudit.queue worker --backend redis --name w1        # long-running consumer
python -m voiceaudit.queue dlq --requeue --backend redis           # retry dead letters
python -m voiceaudit.datagen --profile meridian_v1 --n 400 --seed 20261211 --out data/synthetic
python -m voiceaudit.loadtest --n 100000 --workers 8 --backend redis  # 100k load test, a line every 100 calls
```

The 100k load test (fake judge, so LLM time is excluded) ran at 82.6 calls/s with p99 167 ms and
lost no calls; its report is in [docs/results/](docs/results/). It needs Redis on localhost
(`docker run -d -p 6379:6379 redis:7-alpine`).

## Live models (optional)

1. `ollama pull llama3.1:8b` (Layer 1, local, no limits).
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY` and `GEMINI_API_KEY`. `.env` is git-ignored.
3. Run `python -m voiceaudit run --config config/live.yaml`.

**No GPU?** The graded run (`make run`, tests) never needs one: it uses the offline fake judge. With
`config/live.yaml`, Layer 1 runs Llama 3.1 8B locally, and on a CPU that takes about 3 minutes per request
(15–20 minutes per call). After the first request the run checks where Ollama loaded the model and prints a
warning if it is on the CPU. Use `config/live_groq_l1_packed.yaml` instead: Layer 1 on Groq `gpt-oss-20b`, Layers 2–3
on `gpt-oss-120b`, no local model needed. The live Ollama test only runs with `VOICEAUDIT_LIVE=1`.

Every provider sits behind a rate limiter (rpm, tpm, rpd, tpd). The free-tier limits in `live.yaml` come
from third-party reports and are **unverified**; check your console. The Groq path (`live_groq_l1_packed.yaml`)
was run live on the 12 samples: about 5.4k tokens and 34 s per call; results in [docs/results/](docs/results/).

## Reading the results honestly

The default numbers come from the **fake provider**, a rule-of-thumb heuristic judge that exists so the
pipeline runs offline and deterministically. They measure the plumbing, Layer 0 and the escalation logic,
not the quality of a real LLM. Critical recall on held-out data: 0.979 on the template test split and 0.709
on paraphrased violations (Layer 0 v2 was tuned only on the separate dev paraphrase bank, where it reaches
0.979, so tuning on your own wording overstates). Both are below the 0.98 gate, and the dashboard says FAIL. See `SUBMISSION.md` for the full numbers and assumptions.

## How the offline judge works

No model and no learning: hand-written rules over the transcript text, in two parts.

- **Layer 0** (`layers/layer0.py`) scans every agent sentence for a *concept* and a *condition*, minus an
  *exemption*. A credential request needs a credential (OTP, PIN, "the code we texted you", "numbers on
  the back of your card"), a request cue (tell, read, forward, bata do) and no safety advice ("never
  share"). Shaming needs a target (your office, boss, family, references) plus a contact cue (call, tell,
  baat karein), and no negation ("we will never contact your family"). Stage-gated concepts (legal,
  field visit, bureau) also check the account's DPD. Customer turns are never scanned for conduct, so a
  customer who swears or mentions the police is not the bot's violation. Concepts map to rule IDs
  through the concept map in `rules_v1.yaml`, which is how the same detectors run on the Northwind policy.
- **The fake judge** (`providers/fake.py`) stands in for the LLM. It reads the same prompt a model would and
  checks who said what and in what order (hardship mentioned, then payment pushed; self-harm mentioned,
  then no helpline given; agent claims to be human), and answers in the model's JSON format with a fixed
  0.85 confidence and the exact quoted turn, so evidence checks and escalation run as they would live.

**Why tuning stopped at v2.** The remaining misses are about meaning, not words: an insult with no insult
word ("borrowing and then hiding is all you know"), a hint with no clear verb. A pattern can only catch
those by matching near-copies of the sentences, which is memorising, would fail on new wording and would
start flagging innocent lines. The held-out paraphrase set has also been measured twice (after tuning, and
after two fixes found by fresh unit-test sentences); measuring it after every change would turn it into a
tuning set. Catching meaning is the job of the LLM layers.

How it was tuned without seeing the test sentences: `data/synthetic_dev` is generated from an independently
written paraphrase bank (`python -m voiceaudit.datagen --mode dev_critical`); `scripts/fake_misses.py`
lists misses on a tuning set and refuses test directories; `data/synthetic_hard` (`phrases_holdout.py`) is
only measured.
