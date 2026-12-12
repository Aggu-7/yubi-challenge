"""Static HTML dashboard: one self-contained file, no server, no JS libraries, works offline.

Two metric families, kept apart (CLAUDE.md):
- A. Bot behaviour, from the results store (no labels needed): violations per 1,000
  calls by rule, safety-gate failures, review queue, ASR flags, layer split.
- B. Checker quality, from the metrics JSON (needs labels): precision / recall / F2
  by severity and rule, critical release gate, calibration.

Charts are inline SVG with native tooltips (<title>) and a table beside each.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

from voiceaudit.policy import Policy
from voiceaudit.store import Store

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;
  --text-secondary:#666666;--grid:#e4e4e4;--axis:#bdbdbd;--series-1:#257de0;--ref:#9c9c9c;
  --good:#0aac23;--critical:#dc3c3d;--good-text:#006c10;--critical-text:#b3261e}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
  --surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;
  --axis:#4a4a4a;--series-1:#338ced;--ref:#666666;--good-text:#0aac23;--critical-text:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;
  --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#4a4a4a;--series-1:#338ced;
  --ref:#666666;--good-text:#0aac23;--critical-text:#eb6263}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);min-height:100vh;padding:24px 32px;box-sizing:border-box}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 4px} h3{font-size:14px;margin:20px 0 6px}
.sub,.note{color:var(--text-secondary)} .note{font-size:12px;margin:4px 0 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
.tile{background:var(--surface-2);border-radius:8px;padding:12px 14px}
.tile .v{font-size:26px;font-weight:600} .tile .k{color:var(--text-secondary);font-size:12px}
.row{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:28px;align-items:start}
@media (max-width:900px){.row{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--grid)} th{color:var(--text-secondary);font-weight:500}
td.n,th.n{text-align:right}
details summary{cursor:pointer;color:var(--text-secondary);font-size:12.5px;margin:6px 0}
.badge{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.badge .dot{width:10px;height:10px;border-radius:50%}
.pass{color:var(--good-text)} .pass .dot{background:var(--good)}
.fail{color:var(--critical-text)} .fail .dot{background:var(--critical)}
svg text{fill:var(--text-secondary);font-size:11.5px} svg .lbl{fill:var(--text-primary)}
svg .bar{fill:var(--series-1)} svg .bar:hover{opacity:.8} svg .grid{stroke:var(--grid)}
svg .axis{stroke:var(--axis)} svg .line{stroke:var(--series-1);stroke-width:2;fill:none}
svg .ref{stroke:var(--ref);stroke-dasharray:4 4;stroke-width:1.5}
svg .pt{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def _num(x, d=3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def hbar_chart(rows: list[tuple[str, float, str]], fmt=lambda v: f"{v:.1f}", width: int = 560,
               label_w: int = 190, vmax: float | None = None) -> str:
    """Horizontal bars, one hue, rounded data end, value label at the bar end, tooltip per bar."""
    if not rows:
        return '<p class="note">No data.</p>'
    row_h, bar_h, top = 22, 14, 6
    plot_w = width - label_w - 56
    vmax = vmax or max(v for _, v, _ in rows) or 1.0  # pass vmax=1 for rates: a fixed 0-100% scale
    h = top + row_h * len(rows) + 8
    out = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="bar chart">']
    for q in (0.5, 1.0):
        x = label_w + plot_w * q
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{h - 8}"/>')
    out.append(f'<line class="axis" x1="{label_w}" y1="{top}" x2="{label_w}" y2="{h - 8}"/>')
    for i, (label, v, tip) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        w = max(plot_w * v / vmax, 0.0)
        r = min(4.0, w / 2, bar_h / 2)
        x0 = label_w
        path = (f"M{x0},{y} h{w - r:.2f} a{r},{r} 0 0 1 {r},{r} v{bar_h - 2 * r} "
                f"a{r},{r} 0 0 1 {-r},{r} h{-(w - r):.2f} z") if w > 0 else ""
        out.append(f'<text class="lbl" x="{label_w - 8}" y="{y + bar_h - 3}" text-anchor="end">{_e(label)}</text>')
        out.append(f'<rect x="{x0}" y="{y - 3}" width="{plot_w + 50}" height="{bar_h + 6}" fill="transparent">'
                   f'<title>{_e(tip)}</title></rect>')
        if path:
            out.append(f'<path class="bar" d="{path}"><title>{_e(tip)}</title></path>')
        out.append(f'<text x="{x0 + w + 6:.1f}" y="{y + bar_h - 3}">{_e(fmt(v))}</text>')
    out.append("</svg>")
    return "".join(out)


def calibration_chart(curve: list[dict], size: int = 300) -> str:
    """Reliability curve: mean judge score vs observed violation rate per bin; diagonal = perfect."""
    if not curve:
        return '<p class="note">No calibration data.</p>'
    pad_l, pad_b, pad_t, pad_r = 44, 34, 10, 12
    w = h = size
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def X(v):
        return pad_l + pw * v

    def Y(v):
        return pad_t + ph * (1 - v)

    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="calibration curve">']
    for t in (0, 0.5, 1):
        out.append(f'<line class="grid" x1="{X(0)}" y1="{Y(t):.1f}" x2="{X(1)}" y2="{Y(t):.1f}"/>')
        out.append(f'<text x="{X(0) - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
        out.append(f'<text x="{X(t):.1f}" y="{h - pad_b + 16}" text-anchor="middle">{t:g}</text>')
    out.append(f'<line class="ref" x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}"/>')
    pts = [(X(b["mean_score"]), Y(b["observed_rate"]), b) for b in curve]
    out.append('<polyline class="line" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts) + '"/>')
    for x, y, b in pts:
        tip = (f"score {b['bin'][0]:.1f}-{b['bin'][1]:.1f}: mean {b['mean_score']:.2f}, "
               f"observed {b['observed_rate']:.1%}, n={b['n']}")
        out.append(f'<circle class="pt" cx="{x:.1f}" cy="{y:.1f}" r="5"><title>{_e(tip)}</title></circle>')
    out.append(f'<text x="{X(0.5)}" y="{h - 4}" text-anchor="middle">mean violation score</text>')
    out.append(f'<text transform="translate(11,{Y(0.5)}) rotate(-90)" text-anchor="middle">observed rate</text>')
    out.append("</svg>")
    return "".join(out)


def pr_chart(points: list[dict], op: tuple[float, float] | None, target: float, size: int = 300) -> str:
    """Precision vs recall over all score thresholds (critical rules, pooled). Dashed vertical line =
    recall target; ring = where the pipeline actually operates."""
    if not points:
        return '<p class="note">No critical violations in this data.</p>'
    pad_l, pad_b, pad_t, pad_r = 44, 34, 10, 12
    w = h = size
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def X(v):
        return pad_l + pw * v

    def Y(v):
        return pad_t + ph * (1 - v)

    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="precision-recall curve">']
    for t in (0, 0.5, 1):
        out.append(f'<line class="grid" x1="{X(0)}" y1="{Y(t):.1f}" x2="{X(1)}" y2="{Y(t):.1f}"/>')
        out.append(f'<text x="{X(0) - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
        out.append(f'<text x="{X(t):.1f}" y="{h - pad_b + 16}" text-anchor="middle">{t:g}</text>')
    out.append(f'<line class="ref" x1="{X(target):.1f}" y1="{Y(0)}" x2="{X(target):.1f}" y2="{Y(1)}"/>')
    out.append(f'<text x="{X(target) - 4:.1f}" y="{Y(0) - 6}" text-anchor="end">target {target:.0%}</text>')
    pts = sorted(points, key=lambda p: p["recall"])
    out.append('<polyline class="line" points="' + " ".join(f"{X(p['recall']):.1f},{Y(p['precision']):.1f}"
                                                         for p in pts) + '"/>')
    for p in pts:
        tip = (f"threshold {p['threshold']:.2f}: recall {p['recall']:.1%}, precision {p['precision']:.1%}, "
               f"{p['flagged']:,} pairs flagged")
        out.append(f'<circle class="pt" cx="{X(p["recall"]):.1f}" cy="{Y(p["precision"]):.1f}" r="5">'
                   f'<title>{_e(tip)}</title></circle>')
    if op is not None:
        r, pr = op
        out.append(f'<circle cx="{X(r):.1f}" cy="{Y(pr):.1f}" r="9" fill="none" stroke="var(--text-primary)" '
                   f'stroke-width="2"><title>{_e(f"operating point: recall {r:.1%}, precision {pr:.1%}")}</title></circle>')
    out.append(f'<text x="{X(0.5)}" y="{h - 4}" text-anchor="middle">recall</text>')
    out.append(f'<text transform="translate(11,{Y(0.5)}) rotate(-90)" text-anchor="middle">precision</text>')
    out.append("</svg>")
    return "".join(out)


def _table(head: list[str], rows: list[list], numeric_from: int = 1) -> str:
    th = "".join(f'<th class="{"n" if i >= numeric_from else ""}">{_e(h)}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f'<td class="{"n" if i >= numeric_from else ""}">{_e(c)}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _badge(ok: bool, yes: str = "PASS", no: str = "FAIL") -> str:
    cls, txt, icon = ("pass", yes, "&#10003;") if ok else ("fail", no, "&#10007;")
    return f'<span class="badge {cls}"><span class="dot"></span>{icon} {txt}</span>'


def behaviour_section(store: Store, policy: Policy) -> str:
    pv = policy.version
    n = store.count_calls(pv)
    per1k = store.violations_per_1k(pv)
    with store._lock:
        c = store.conn
        failing = c.execute("SELECT COUNT(DISTINCT call_id) FROM verdicts WHERE policy_version=? AND "
                            "verdict='violated' AND severity='critical'", (pv,)).fetchone()[0]
        any_v = c.execute("SELECT COUNT(DISTINCT call_id) FROM verdicts WHERE policy_version=? AND verdict='violated'",
                          (pv,)).fetchone()[0]
        start = dict(c.execute("SELECT start_layer, COUNT(*) FROM calls WHERE policy_version=? GROUP BY start_layer",
                               (pv,)).fetchall())
        decided = dict(c.execute("SELECT decided_by, COUNT(*) FROM verdicts WHERE policy_version=? AND "
                                 "verdict='violated' GROUP BY decided_by", (pv,)).fetchall())
        flags_rows = c.execute("SELECT flags_json FROM calls WHERE policy_version=?", (pv,)).fetchall()
    flags: dict[str, int] = {}
    for (fj,) in flags_rows:
        for f in json.loads(fj):
            flags[f["kind"]] = flags.get(f["kind"], 0) + 1
    review = store.review_queue()
    titles = {r.id: r.title for r in policy.rules}
    top = sorted(per1k.items(), key=lambda kv: -kv[1]["per_1k"])[:15]
    bars = [(f"{rid} ({v['severity']})", v["per_1k"],
             f"{rid} {titles.get(rid, '')}: {v['count']} calls, {v['per_1k']:.1f} per 1k ({v['severity']})")
            for rid, v in top]
    tiles = [
        (f"{n:,}", "calls audited"),
        (_pct(failing / n if n else 0), f"safety-gate FAIL ({failing} calls with a critical violation)"),
        (_pct(any_v / n if n else 0), "calls with any violation"),
        (f"{len(review):,}", "open review items (critical / unresolved)"),
        (f"{flags.get('low_asr_confidence', 0):,}", "low-ASR-confidence turns flagged"),
    ]
    review_rows = [[r["call_id"], r["rule_id"], r["severity"], r["reason"][:90]] for r in review[:25]]
    return f"""
<h2>A. Bot behaviour <span class="sub">(from the results store; no labels needed)</span></h2>
<div class="tiles">{''.join(f'<div class="tile"><div class="v">{_e(v)}</div><div class="k">{_e(k)}</div></div>' for v, k in tiles)}</div>
<div class="row">
  <div><h3>Violations per 1,000 calls, by rule (top 15)</h3>{hbar_chart(bars)}
    <details><summary>Table view</summary>{_table(["rule", "title", "severity", "calls", "per 1k"],
        [[rid, titles.get(rid, ""), v["severity"], v["count"], f"{v['per_1k']:.1f}"] for rid, v in top], 3)}</details></div>
  <div><h3>Starting layer (set by transcript tokens)</h3>
    {hbar_chart([(k, start.get(k, 0), f"{k}: {start.get(k, 0)} calls") for k in ("layer1", "layer2", "layer3")],
                fmt=lambda v: f"{v:.0f}", width=420, label_w=80)}
    <h3>Who decided each violation</h3>
    {hbar_chart([(k, v, f"{k}: {v} violations") for k, v in sorted(decided.items())],
                fmt=lambda v: f"{v:.0f}", width=420, label_w=80)}
    <p class="note">Token count sets only the minimum layer; escalation can push a rule higher, never lower.</p></div>
</div>
<h3>Human review queue <span class="sub">(first 25 of {len(review)}, critical first)</span></h3>
{_table(["call", "rule", "severity", "reason"], review_rows, 9)}
"""


def quality_section(m: dict) -> str:
    gate = m["critical_release_gate"]
    sev = m["breakdowns"]["severity"]
    rows = [["overall", m["overall"]["tp"], m["overall"]["fp"], m["overall"]["fn"], _num(m["overall"]["precision"]),
             _num(m["overall"]["recall"]), _num(m["overall"]["f2"])]]
    rows += [[k, v["tp"], v["fp"], v["fn"], _num(v["precision"]), _num(v["recall"]), _num(v["f2"])]
             for k, v in sev.items()]
    lang = [[k, v["support"], _num(v["recall"]), _num(v["f2"])] for k, v in m["breakdowns"]["language"].items()]
    layer = [[k, v["support"], _num(v["recall"]), _num(v["f2"])] for k, v in m["breakdowns"]["start_layer"].items()]
    rule_rows = [[k, v["tp"], v["fp"], v["fn"], _num(v["precision"]), _num(v["recall"])]
                 for k, v in m["breakdowns"]["rule"].items() if v["support"] or v["fp"]]
    worst = sorted(((k, v) for k, v in m["breakdowns"]["rule"].items()
                    if v["support"] and (v["recall"] or 0) < 1),
                   key=lambda kv: (kv[1]["recall"] if kv[1]["recall"] is not None else 1))[:10]
    sg, ev, cal = m["safety_gate"], m["evidence_turn_accuracy"], m.get("calibration") or {}
    return f"""
<h2>B. Checker quality <span class="sub">(against labels; {m['n_calls']} calls, {m['n_pairs']:,} call x rule pairs)</span></h2>
<p>Critical release gate (95% lower bound of critical recall &ge; {gate['required_recall']:.0%}):
recall {_pct(gate['recall'])}, 95% range {_pct(gate['recall_ci95'][0])}&ndash;{_pct(gate['recall_ci95'][1])}
over {gate['critical_violations']} critical violations ({gate['missed']} missed) &nbsp; {_badge(gate['passed'])}</p>
<p class="note">Showing {gate['required_recall']:.0%} needs at least {gate['positives_needed_with_zero_misses']}
critical violations with zero misses. Misses are invisible in production: audit a random sample of passed calls.</p>
<div class="row">
  <div><h3>Precision, recall, F2</h3>{_table(["", "TP", "FP", "FN", "precision", "recall", "F2"], rows)}
    <h3>By language</h3>{_table(["language", "violations", "recall", "F2"], lang)}
    <h3>By starting layer</h3>{_table(["layer", "violations", "recall", "F2"], layer)}
    <p class="note">Safety gate per call: {sg['correct']}/{sg['calls']} correct, missed FAIL {sg['missed_fail']},
      false FAIL {sg['false_fail']}. Evidence points at the labelled turn: {ev['correct']}/{ev['scored']}.</p></div>
  <div><h3>Calibration (reliability curve)</h3>{calibration_chart(cal.get('curve', []))}
    <p class="note">Dashed line = perfectly calibrated. ECE {_num(cal.get('ece'))} over {cal.get('pairs', 0):,} pairs.
      Scores are bimodal, as expected; the 0.2-0.8 band is the escalation zone.</p>
    <details><summary>Table view</summary>{_table(["bin", "n", "mean score", "observed"],
        [[f"{b['bin'][0]:.1f}-{b['bin'][1]:.1f}", b["n"], _num(b["mean_score"], 2), _pct(b["observed_rate"])]
         for b in cal.get("curve", [])])}</details>
    <h3>Precision vs recall, critical rules</h3>{pr_chart(m.get('pr_curve_critical') or [],
        (sev['critical']['recall'], sev['critical']['precision'])
        if sev.get('critical') and sev['critical']['recall'] is not None and sev['critical']['precision'] is not None
        else None, gate['required_recall'])}
    <p class="note">Each dot is a score threshold; the ring is where the pipeline operates. Moving left to
      right catches more violations at the price of more false alarms for human review.</p>
    <details><summary>Table view</summary>{_table(["threshold", "recall", "precision", "pairs flagged"],
        [[f"{p['threshold']:.2f}", _pct(p['recall']), _pct(p['precision']), f"{p['flagged']:,}"]
         for p in m.get('pr_curve_critical') or []])}</details>
    <h3>Lowest-recall rules</h3>
    {hbar_chart([(k, v["recall"] or 0.0, f"{k}: recall {_pct(v['recall'])} ({v['tp']}/{v['support']})") for k, v in worst],
                fmt=lambda v: f"{v:.0%}", width=420, label_w=80, vmax=1.0)}</div>
</div>
<details><summary>All rules with labelled violations or false positives</summary>
{_table(["rule", "TP", "FP", "FN", "precision", "recall"], rule_rows)}</details>
"""


def render(store: Store, policy: Policy, metrics: dict | None = None, title: str = "Voice-agent audit",
           subtitle: str = "") -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    quality = quality_section(metrics) if metrics else \
        '<h2>B. Checker quality</h2><p class="note">No labels for this run.</p>'
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head>
<body><div class="viz-root">
<h1>{_e(title)}</h1>
<p class="sub">Policy {_e(policy.source)} v{_e(policy.version)} ({_e(policy.bank_name)}) &middot; {_e(subtitle)} &middot; generated {now}</p>
{behaviour_section(store, policy)}
{quality}
</div></body></html>"""


def write(path: Path, store: Store, policy: Policy, metrics: dict | None = None, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(store, policy, metrics, **kw), encoding="utf-8")
    return path
