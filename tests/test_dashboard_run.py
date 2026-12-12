"""Dashboard rendering and the one-command run (samples suite, offline)."""

import json

from voiceaudit.__main__ import main as run_main
from voiceaudit.dashboard import calibration_chart, hbar_chart, render
from voiceaudit.policy import load_policy
from voiceaudit.store import Store


def test_hbar_chart_escapes_and_scales():
    svg = hbar_chart([("<b>COL-01</b>", 2.0, "tip & more"), ("COL-02", 1.0, "t")])
    assert "&lt;b&gt;" in svg and "<b>" not in svg and "tip &amp; more" in svg
    assert hbar_chart([]).startswith("<p")


def test_calibration_chart_has_reference_diagonal():
    svg = calibration_chart([{"bin": [0.0, 0.1], "n": 5, "mean_score": 0.05, "observed_rate": 0.0},
                             {"bin": [0.9, 1.0], "n": 5, "mean_score": 0.95, "observed_rate": 1.0}])
    assert 'class="ref"' in svg and svg.count("<circle") == 2


def test_dashboard_without_labels_renders_behaviour_only():
    page = render(Store(), load_policy())
    assert "A. Bot behaviour" in page and "No labels for this run" in page


def test_one_command_run_on_samples(tmp_path):
    assert run_main(["run", "--suite", "samples", "--out", str(tmp_path)]) == 0
    [summary] = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["calls"] == summary["stored"] == 12 and summary["dead_lettered"] == 0
    page = (tmp_path / "samples" / "dashboard.html").read_text(encoding="utf-8")
    assert "B. Checker quality" in page and "Critical release gate" in page
    assert (tmp_path / "samples" / "results.db").exists()
    metrics = json.loads((tmp_path / "samples" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_calls"] == 12


def test_written_config_only_tightens_clean_thresholds(tmp_path):
    import yaml

    from voiceaudit.config import PipelineConfig
    from voiceaudit.eval.__main__ import main as eval_main

    out = tmp_path / "tuned.yaml"
    assert eval_main(["data/samples", "--target-recall", "0.98", "--write-config", str(out),
                      "--out", str(tmp_path / "m.json")]) == 0
    cfg = PipelineConfig.model_validate(yaml.safe_load(out.read_text(encoding="utf-8")))
    assert all(v < cfg.escalation.low for v in cfg.escalation.rule_low.values())


def test_eval_prints_one_progress_line_per_call(tmp_path, capsys):
    from voiceaudit.eval.__main__ import main as eval_main

    assert eval_main(["data/samples", "--out", str(tmp_path / "m.json")]) == 0
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[")]
    n = len(list((__import__("pathlib").Path("data/samples/calls")).glob("*.json")))
    assert len(lines) == n
    assert lines[-1].startswith(f"[{n}/{n}]") and "caught" in lines[-1] and "critical missed" in lines[-1]


def test_eval_quiet_prints_no_progress(tmp_path, capsys):
    from voiceaudit.eval.__main__ import main as eval_main

    assert eval_main(["data/samples", "--quiet", "--out", str(tmp_path / "m.json")]) == 0
    assert not [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[")]
