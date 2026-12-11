"""python -m voiceaudit.eval <data_dir>  ->  metrics table on stdout + out/metrics.json

<data_dir> holds calls/*.json and labels.json. Labels are read only here, after
the audit has produced its reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from voiceaudit.eval.metrics import evaluate, format_table
from voiceaudit.layers.layer0 import layer0_report
from voiceaudit.policy import DEFAULT_RULES_PATH, load_calls, load_labels, load_policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m voiceaudit.eval", description=__doc__)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path("data/samples"))
    parser.add_argument("--policy", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--out", type=Path, default=Path("out/metrics.json"))
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    policy = load_policy(args.policy)
    calls = load_calls(args.data_dir / "calls")
    if not calls:
        parser.error(f"no calls found in {args.data_dir / 'calls'}")
    reports = [layer0_report(c, policy) for c in calls]
    result = evaluate(reports, load_labels(args.data_dir / "labels.json"), policy)

    print(format_table(result))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
