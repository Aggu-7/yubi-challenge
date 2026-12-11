"""Filler-filter benchmark: tokens saved and calls whose starting layer drops.

    python -m voiceaudit.preprocess.filler_bench data/samples data/synthetic/tune data/synthetic/test

Token counts are on the labelled-line transcript the judges receive (o200k
tokenizer, or the 1.6 tokens/word fallback offline). Starting layer and chunking
follow config routing (default: <=700 L1, <=1,500 L2, else L3, chunk >7,000).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from voiceaudit.config import load_config
from voiceaudit.policy import load_calls
from voiceaudit.preprocess.filler import filter_call, is_filler
from voiceaudit.preprocess.format import TokenCounter, format_transcript
from voiceaudit.router import needs_chunking, start_layer


def bench(dirs: list[Path], config: Path | None = None) -> dict:
    routing = load_config(config).routing
    counter = TokenCounter()
    rows = []
    for d in dirs:
        for call in load_calls(d / "calls"):
            out = filter_call(call)
            before, after = counter.count(format_transcript(call)), counter.count(format_transcript(out))
            removed = Counter(t.lower().strip(",.?!") for turn in call.turns for t in turn.text.split() if is_filler(t))
            rows.append({
                "call_id": call.call_id, "set": str(d), "tokens_before": before, "tokens_after": after,
                "layer_before": start_layer(before, routing).value, "layer_after": start_layer(after, routing).value,
                "chunk_before": needs_chunking(before, routing), "chunk_after": needs_chunking(after, routing),
                "turns_changed": sum(a.text != b.text for a, b in zip(call.turns, out.turns)),
                "removed": dict(removed),
            })
    tb, ta = sum(r["tokens_before"] for r in rows), sum(r["tokens_after"] for r in rows)
    moves = Counter(f'{r["layer_before"]}->{r["layer_after"]}' for r in rows if r["layer_before"] != r["layer_after"])
    removed = Counter()
    for r in rows:
        removed.update(r["removed"])
    saved = sorted(1 - r["tokens_after"] / r["tokens_before"] for r in rows if r["tokens_before"])
    return {
        "calls": len(rows),
        "tokens_before": tb, "tokens_after": ta, "tokens_saved": tb - ta,
        "saved_share": (tb - ta) / tb if tb else 0.0,
        "saved_share_per_call": {"p50": saved[len(saved) // 2], "p90": saved[int(len(saved) * 0.9)],
                                 "max": saved[-1]} if saved else {},
        "calls_changed": sum(r["tokens_after"] < r["tokens_before"] for r in rows),
        "turns_changed": sum(r["turns_changed"] for r in rows),
        "layer_moves": dict(moves), "calls_dropping_a_layer": sum(moves.values()),
        "layer_split_before": dict(Counter(r["layer_before"] for r in rows)),
        "layer_split_after": dict(Counter(r["layer_after"] for r in rows)),
        "chunked_before": sum(r["chunk_before"] for r in rows), "chunked_after": sum(r["chunk_after"] for r in rows),
        "removed_tokens": dict(removed.most_common()),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="voiceaudit.preprocess.filler_bench")
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("out/filler_bench.json"))
    args = p.parse_args(argv)
    r = bench(args.dirs, args.config)
    print(f"calls={r['calls']}  changed={r['calls_changed']}  turns changed={r['turns_changed']}")
    print(f"tokens {r['tokens_before']:,} -> {r['tokens_after']:,}  saved {r['tokens_saved']:,} "
          f"({r['saved_share']:.1%})  per call p50={r['saved_share_per_call'].get('p50', 0):.1%} "
          f"p90={r['saved_share_per_call'].get('p90', 0):.1%} max={r['saved_share_per_call'].get('max', 0):.1%}")
    print(f"start layer before {r['layer_split_before']}  after {r['layer_split_after']}")
    print(f"calls dropping a layer: {r['calls_dropping_a_layer']} {r['layer_moves']}  "
          f"chunked {r['chunked_before']} -> {r['chunked_after']}")
    print(f"removed: {r['removed_tokens']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
