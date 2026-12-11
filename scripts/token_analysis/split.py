import math
import random

random.seed(7)

# outcome: (share, median minutes, spread sigma for lognormal)
OUTCOMES = {
    "third_party_or_wrong_person": (0.15, 1.0, 0.35),
    "refusal_or_callback":         (0.20, 1.5, 0.40),
    "quick_promise_to_pay":        (0.30, 3.0, 0.30),
    "negotiation":                 (0.20, 5.0, 0.30),
    "hardship_dispute_complaint":  (0.10, 6.0, 0.35),
    "long_escalation_adversarial": (0.05, 9.0, 0.30),
}
HINGLISH_SHARE = 0.40
WPM = 130
TOK_PER_WORD = {"en": 1.39, "hi": 1.81}
L1_MAX, L2_MAX = 700, 1500
N = 100_000

names = list(OUTCOMES)
weights = [OUTCOMES[n][0] for n in names]
mins, toks, tiers = [], [], {1: 0, 2: 0, 3: 0}
per_outcome_tier = {n: {1: 0, 2: 0, 3: 0} for n in names}

for _ in range(N):
    o = random.choices(names, weights)[0]
    _, med, sig = OUTCOMES[o]
    m = random.lognormvariate(math.log(med), sig)
    lang = "hi" if random.random() < HINGLISH_SHARE else "en"
    t = m * WPM * TOK_PER_WORD[lang]
    tier = 1 if t <= L1_MAX else 2 if t <= L2_MAX else 3
    mins.append(m); toks.append(t); tiers[tier] += 1
    per_outcome_tier[o][tier] += 1

mins.sort(); toks.sort()
q = lambda xs, p: xs[int(p * (len(xs) - 1))]
print(f"minutes  median {q(mins,.5):.1f}  mean {sum(mins)/N:.1f}  p90 {q(mins,.9):.1f}  p99 {q(mins,.99):.1f}")
print(f"tokens   median {q(toks,.5):.0f}  mean {sum(toks)/N:.0f}  p90 {q(toks,.9):.0f}  p99 {q(toks,.99):.0f}")
print("starting layer split:", {k: f"{v/N:.0%}" for k, v in tiers.items()})
for o in names:
    c = per_outcome_tier[o]; s = sum(c.values())
    print(f"  {o:30s}", {k: f"{v/s:.0%}" for k, v in c.items()})
