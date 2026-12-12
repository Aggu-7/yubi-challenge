"""The load-test harness: small in-memory run, every call accounted for, progress every N calls."""

import json

from voiceaudit.loadtest import main


def test_small_load_run_keeps_the_queue_invariant_and_reports_progress(tmp_path, capsys):
    assert main(["--n", "60", "--workers", "2", "--every", "20", "--gen-procs", "1", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    progress = [ln for ln in out.splitlines() if ln.startswith("[")]
    assert [ln.split("/")[0].strip("[ ") for ln in progress] == ["20", "40", "60"]
    report = json.loads(next(tmp_path.glob("report_memory_2w_60.json")).read_text(encoding="utf-8"))
    inv = report["invariant"]
    assert inv == {"stored": 60, "dead_lettered": 0, "lost": 0, "stored_and_dead": 0,
                   "stored_in_two_shards": 0, "unexpected_ids": 0}
    assert report["latency_ms"]["p50"] > 0 and "NOT included" in report["judge"]
