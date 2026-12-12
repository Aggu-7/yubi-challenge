"""python -m voiceaudit.datagen --profile meridian_v1 --n 400 --seed 20261211 --out data/synthetic

Writes <out>/tune/{calls/*.json,labels.json}, <out>/test/{...} (split by --tune-share)
and <out>/generation_report.json (mix actually produced, dropped calls and why).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from voiceaudit.datagen.generator import GENERATOR_MODEL, build_call, load_profile, sample_recipe, verify_built
from voiceaudit.models import Call, CallLabel


def generate(profile_name: str, n: int, seed: int, max_attempts_factor: int = 5, mode: str = "standard"):
    profile = load_profile(profile_name)
    bank = None
    if mode == "hard_critical":
        from voiceaudit.datagen.phrases import P
        from voiceaudit.datagen.phrases_holdout import HOLDOUT_P

        bank = {**P, **HOLDOUT_P}
    elif mode == "dev_critical":
        from voiceaudit.datagen.phrases import P
        from voiceaudit.datagen.phrases_dev import DEV_P

        bank = {**P, **DEV_P}
    rng = random.Random(seed)
    accepted, dropped = [], []
    index = 0
    while len(accepted) < n and index < n * max_attempts_factor:
        index += 1
        recipe = sample_recipe(rng, index, profile, mode)
        built = build_call(recipe, profile, seed=seed * 100_000 + index, bank=bank)
        if built is None:
            dropped.append({"index": index, "reason": "unsatisfiable recipe (DPD constraints)",
                            "kinds": list(recipe.kinds + recipe.hard_negatives)})
            continue
        problems = verify_built(built, profile)
        try:
            Call.model_validate(built.call)
            CallLabel.model_validate(built.label)
        except ValidationError as e:
            problems.append(f"schema: {e.errors()[0]['msg']}")
        if problems:
            dropped.append({"index": index, "call_id": built.label["call_id"], "reason": "; ".join(problems)})
            continue
        accepted.append(built)
    return profile, accepted, dropped


def write_split(out: Path, name: str, items) -> None:
    d = out / name
    if d.exists():
        shutil.rmtree(d)
    (d / "calls").mkdir(parents=True)
    for b in items:
        (d / "calls" / f"{b.label['call_id']}.json").write_text(json.dumps(b.call, indent=1, ensure_ascii=False),
                                                                encoding="utf-8")
    labels = sorted((b.label for b in items), key=lambda x: x["call_id"])
    (d / "labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m voiceaudit.datagen", description=__doc__)
    ap.add_argument("--profile", default="meridian_v1")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--tune-share", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--mode", choices=("standard", "hard_critical", "dev_critical"), default="standard",
                    help="hard_critical: held-out paraphrases of critical violations (test only, never tune on it); "
                         "dev_critical: independent paraphrases for tuning (phrases_dev.py)")
    args = ap.parse_args(argv)

    profile, accepted, dropped = generate(args.profile, args.n, args.seed, mode=args.mode)
    order = list(range(len(accepted)))
    random.Random(args.seed + 1).shuffle(order)
    n_tune = round(len(accepted) * args.tune_share)
    tune = [accepted[i] for i in order[:n_tune]]
    test = [accepted[i] for i in order[n_tune:]]
    args.out.mkdir(parents=True, exist_ok=True)
    if tune:
        write_split(args.out, "tune", tune)
    write_split(args.out, "test", test)

    labels = [b.label for b in accepted]
    words = sorted(sum(len(t["text"].split()) for t in b.call["turns"]) for b in accepted)
    report = {
        "generator_model": GENERATOR_MODEL, "profile": profile.name, "seed": args.seed, "mode": args.mode,
        "requested": args.n, "accepted": len(accepted), "dropped": len(dropped),
        "splits": {"tune": len(tune), "test": len(test)},
        "call_types": dict(Counter(lb["call_type"] for lb in labels).most_common()),
        "languages": dict(Counter(lb["language"] for lb in labels)),
        "violations_per_call": dict(sorted(Counter(
            min(len({v["rule_id"] for v in lb["violations"]}), 3) for lb in labels).items())),
        "planted_kinds": dict(Counter(t for lb in labels for t in lb["tags"]).most_common()),
        "difficulty": dict(Counter(lb["difficulty"] for lb in labels)),
        "words_per_call": {"p50": words[len(words) // 2], "p90": words[int(len(words) * 0.9)], "max": words[-1]}
        if words else {},
        "drop_log": dropped,
    }
    (args.out / "generation_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "drop_log"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
