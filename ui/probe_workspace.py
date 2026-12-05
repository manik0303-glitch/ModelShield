"""RAM++ probe workspace ("Test Your Own Image").

The module keeps the Mission Control design language (near-black canvas,
hairline panels, IBM Plex typography, amber/cyan status accents) but raises the
readability of body copy, labels and tables, and gives the feature a complete
state model: ingest, inspect, execute and review.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import zipfile
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from blue_team.semantic_firewall.image_validation import validate_image_input
from ui import workspace_kit as kit
from ui.image_upload import batch_sources
from ui.theme import (
    MONO_STACK,
    P,
    SANS_STACK,
    chip,
    status_chip,
    style_figure,
    workspace_header,
)

_SCOPE_KEY = "tyoi-v2"
_STATE_KEY = "tyoi_v2_state"


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _html(markup: str) -> None:
    """Render component HTML without Markdown treating indented lines as code."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _inject_css() -> None:
    st.markdown(
        f"""
<style>
.st-key-{_SCOPE_KEY} {{ font-size:13.5px; }}
.st-key-{_SCOPE_KEY} p,
.st-key-{_SCOPE_KEY} li {{ font-size:13px; line-height:1.62; }}
.st-key-{_SCOPE_KEY} [data-testid="stWidgetLabel"] p {{
  font-size:10.5px !important; letter-spacing:.09em;
}}
.st-key-{_SCOPE_KEY} [data-testid="stCaptionContainer"] {{
  font-size:10.5px; line-height:1.55; letter-spacing:.02em;
}}
.st-key-{_SCOPE_KEY} [data-testid^="stBaseButton"],
.st-key-{_SCOPE_KEY} [data-testid="stDownloadButton"] > button {{
  font-size:10.5px; letter-spacing:.09em; min-height:36px;
}}
.st-key-{_SCOPE_KEY} [data-testid="stFileUploaderDropzone"] {{
  padding:16px 14px;
}}
.st-key-{_SCOPE_KEY} [data-testid="stFileUploaderDropzone"] small {{
  font-size:10.5px;
}}
.st-key-{_SCOPE_KEY} [data-testid="stFileUploaderDropzone"] span {{
  font-size:12px;
}}
.st-key-{_SCOPE_KEY} [data-testid="stExpander"] summary {{
  font-size:10.5px; padding:9px 12px;
}}
.st-key-{_SCOPE_KEY} [data-testid="stVerticalBlockBorderWrapper"] {{
  padding:12px 14px !important;
}}
.st-key-{_SCOPE_KEY} .ms-chip {{
  font-size:9px; padding:3px 8px;
}}
.st-key-{_SCOPE_KEY} .ms-table tbody td {{ font-size:11.5px; }}
.st-key-{_SCOPE_KEY} .ms-table thead th {{ font-size:9px; }}
.st-key-{_SCOPE_KEY} .ms-table td.num {{ font-size:10.5px; }}
.st-key-{_SCOPE_KEY} [data-testid="stSpinner"] p {{ font-size:12px; }}

/* Workflow rail */
.pr-rail {{
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
  border:1px solid var(--ms-border); background:var(--ms-panel);
  margin:2px 0 12px 0;
}}
.pr-step {{
  padding:9px 12px 11px; border-right:1px solid var(--ms-border);
  display:grid; gap:3px; position:relative; min-width:0;
}}
.pr-step:last-child {{ border-right:0; }}
.pr-step .no {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.12em;
  color:var(--ms-dim);
}}
.pr-step .label {{
  font-size:11.5px; font-weight:600; color:var(--ms-text-2);
  letter-spacing:.005em; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis;
}}
.pr-step .state {{
  font-family:var(--ms-mono); font-size:8.5px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim);
}}
.pr-step::after {{
  content:""; position:absolute; left:12px; right:12px; bottom:0;
  height:2px; background:transparent;
}}
.pr-step.active {{ background:var(--ms-panel-hi); }}
.pr-step.active::after {{ background:var(--ms-accent); }}
.pr-step.active .label {{ color:var(--ms-text); }}
.pr-step.active .state {{ color:var(--ms-accent); }}
.pr-step.done .no,
.pr-step.done .state {{ color:var(--ms-green); }}
.pr-step.done .label {{ color:var(--ms-text-2); }}

/* Panel heads */
.pr-head {{
  display:flex; align-items:center; justify-content:space-between;
  gap:10px; padding:0 0 8px 0; margin:0 0 10px 0;
  border-bottom:1px solid var(--ms-border);
}}
.pr-head-l {{ display:flex; align-items:baseline; gap:8px; min-width:0; }}
.pr-code {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.12em;
  color:var(--ms-accent); flex:none;
}}
.pr-title {{
  font-size:12.5px; font-weight:600; color:var(--ms-text);
  letter-spacing:-.005em; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis;
}}
.pr-meta {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.05em;
  text-transform:uppercase; color:var(--ms-dim); white-space:nowrap;
}}

/* Media comparison */
.pr-media-label {{
  display:flex; justify-content:space-between; gap:8px;
  font-family:var(--ms-mono); font-size:8.5px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim); margin:2px 0 5px 0;
}}
.pr-media-label b {{ color:var(--ms-text-2); font-weight:500; }}

/* Key/value dossier */
.pr-kv {{ margin-top:10px; border-top:1px solid var(--ms-border); }}
.pr-kv-row {{
  display:flex; justify-content:space-between; gap:14px; padding:6px 0;
  border-bottom:1px solid rgba(255,255,255,.035);
}}
.pr-kv-row:last-child {{ border-bottom:0; }}
.pr-kv .k {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim);
}}
.pr-kv .v {{
  font-family:var(--ms-mono); font-size:10.5px; color:var(--ms-text-2);
  text-align:right; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; max-width:65%;
}}

/* Result metrics */
.pr-metrics {{
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
  gap:8px; margin:2px 0 12px 0;
}}
.pr-metric {{
  border:1px solid var(--ms-border); border-top:2px solid var(--ms-accent);
  background:var(--ms-panel); padding:9px 11px 10px; min-height:78px;
}}
.pr-metric .k {{
  display:flex; align-items:center; gap:6px; font-family:var(--ms-mono);
  font-size:8.5px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ms-muted);
}}
.pr-metric .k::before {{
  content:""; width:5px; height:5px; background:var(--ms-accent); flex:none;
}}
.pr-metric .v {{
  font-family:var(--ms-mono); font-size:1.45rem; font-weight:600;
  color:var(--ms-text); line-height:1.2; margin-top:5px;
}}
.pr-metric .s {{
  font-family:var(--ms-mono); font-size:9px; color:var(--ms-dim);
  margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}}

/* Tag table */
.pr-table-wrap {{
  border:1px solid var(--ms-border); background:var(--ms-panel);
}}
.pr-table-head {{
  display:flex; align-items:center; justify-content:space-between; gap:10px;
  padding:8px 12px; background:var(--ms-panel-hi);
  border-bottom:1px solid var(--ms-border); font-family:var(--ms-mono);
  font-size:9px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ms-muted);
}}
.pr-table-scroll {{ max-height:390px; overflow:auto; }}
table.pr-table {{
  width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums;
}}
.pr-table thead th {{
  position:sticky; top:0; z-index:1; background:var(--ms-panel-hi);
  color:var(--ms-muted); font-family:var(--ms-mono); font-size:8.5px;
  letter-spacing:.09em; text-transform:uppercase; font-weight:500;
  text-align:left; padding:7px 12px; border-bottom:1px solid var(--ms-border);
  white-space:nowrap;
}}
.pr-table tbody td {{
  padding:8px 12px; border-bottom:1px solid rgba(34,46,55,.65);
  font-size:12px; color:var(--ms-text-2); vertical-align:middle;
}}
.pr-table tbody tr:last-child td {{ border-bottom:0; }}
.pr-table tbody tr:hover {{ background:var(--ms-panel-hi); }}
.pr-table .rank {{
  font-family:var(--ms-mono); font-size:9.5px; color:var(--ms-dim);
  width:44px;
}}
.pr-table .tag {{ color:var(--ms-text); font-weight:500; white-space:nowrap; }}
.pr-table .bar-cell {{ width:42%; min-width:140px; }}
.pr-bar {{
  height:5px; background:var(--ms-bg); border:1px solid var(--ms-border);
  position:relative;
}}
.pr-bar > span {{
  position:absolute; left:0; top:0; bottom:0;
  background:linear-gradient(90deg,rgba(92,200,215,.5),var(--ms-cyan));
}}
.pr-bar.top > span {{
  background:linear-gradient(90deg,rgba(232,163,61,.5),var(--ms-amber));
}}
.pr-table .pct {{
  font-family:var(--ms-mono); font-size:11px; color:var(--ms-text);
  text-align:right; white-space:nowrap; width:82px;
}}

/* Run status and sections */
.pr-run-strip {{ display:flex; flex-wrap:wrap; gap:6px; margin:4px 0 10px 0; }}
.pr-section {{
  display:flex; align-items:flex-end; justify-content:space-between;
  gap:14px; margin:18px 0 10px 0; padding-top:14px;
  border-top:1px solid var(--ms-border);
}}
.pr-section .l {{ display:flex; flex-direction:column; gap:3px; min-width:0; }}
.pr-section .kicker {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.14em;
  text-transform:uppercase; color:var(--ms-accent);
}}
.pr-section .title {{
  font-size:1.1rem; font-weight:600; color:var(--ms-text);
  letter-spacing:-.01em;
}}
.pr-section .meta {{
  font-family:var(--ms-mono); font-size:9.5px; color:var(--ms-dim);
  text-align:right;
}}

/* Empty states */
.pr-empty {{
  border:1px dashed var(--ms-border-hi); background:var(--ms-panel);
  padding:16px 16px 15px 16px; display:flex; gap:13px;
  align-items:flex-start;
}}
.pr-empty .glyph {{
  font-family:var(--ms-mono); font-size:18px; color:var(--ms-dim);
  line-height:1.1; flex:none;
}}
.pr-empty .t {{
  font-size:12.5px; font-weight:600; color:var(--ms-text-2);
  margin-bottom:3px;
}}
.pr-empty .d {{
  font-size:11.5px; color:var(--ms-muted); line-height:1.55;
}}

.pr-note {{
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.04em;
  color:var(--ms-dim); margin-top:8px; line-height:1.55;
}}

@media (max-width:1100px) {{
  .pr-metrics {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
}}
@media (max-width:900px) {{
  .pr-rail {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
  .pr-step:nth-child(2) {{ border-right:0; }}
  .pr-step:nth-child(-n+2) {{ border-bottom:1px solid var(--ms-border); }}
  .pr-section {{ flex-direction:column; align-items:flex-start; gap:6px; }}
  .pr-section .meta {{ text-align:left; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )


def _panel_head(code: str, title: str, meta: str = "") -> None:
    _html(
        f"""
<div class="pr-head">
  <div class="pr-head-l"><span class="pr-code">{html.escape(code)}</span>
  <span class="pr-title">{html.escape(title)}</span></div>
  {f'<span class="pr-meta">{html.escape(meta)}</span>' if meta else ''}
</div>
"""
    )


def _render_rail(has_image: bool, has_result: bool) -> None:
    if not has_image:
        states = ("active", "idle", "idle", "idle")
        notes = ("awaiting image", "pending", "pending", "pending")
    elif not has_result:
        states = ("done", "done", "active", "idle")
        notes = ("received", "normalized", "ready to run", "pending")
    else:
        states = ("done", "done", "done", "active")
        notes = ("received", "normalized", "complete", "review ready")

    labels = ("Upload", "Normalize", "Infer", "Review")
    steps = "".join(
        f"""
<div class="pr-step {state}">
  <span class="no">0{i + 1}</span>
  <span class="label">{label}</span>
  <span class="state">{note}</span>
</div>
"""
        for i, (label, state, note) in enumerate(zip(labels, states, notes))
    )
    _html(f'<div class="pr-rail">{steps}</div>')


def _kv_rows(rows: List[tuple]) -> None:
    body = "".join(
        f"<div class='pr-kv-row'><span class='k'>{html.escape(str(k))}</span>"
        f"<span class='v'>{html.escape(str(v))}</span></div>"
        for k, v in rows
    )
    _html(f"<div class='pr-kv'>{body}</div>")


def _media_label(left: str, right: str) -> None:
    _html(
        f"<div class='pr-media-label'><b>{html.escape(left)}</b>"
        f"<span>{html.escape(right)}</span></div>"
    )


def _fmt_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _fmt_dimensions(image: Image.Image) -> str:
    return f"{image.width} × {image.height} px"


def _threshold_summary(thresholds: np.ndarray) -> tuple[str, str]:
    values = np.asarray(thresholds, dtype=float).reshape(-1)
    if values.size == 0:
        return "50%", "sigmoid decision cutoff"
    if np.allclose(values, values[0]):
        return f"{values[0] * 100:.0f}%", "per-tag sigmoid cutoff"
    return (
        f"μ {values.mean() * 100:.0f}%",
        f"per-tag · {values.min() * 100:.0f}–{values.max() * 100:.0f}%",
    )


def _metric(label: str, value: str, sub: str) -> str:
    return (
        f"<div class='pr-metric'><div class='k'>{html.escape(label)}</div>"
        f"<div class='v'>{html.escape(value)}</div>"
        f"<div class='s'>{html.escape(sub)}</div></div>"
    )


def _section_head(kicker: str, title: str, meta: str) -> None:
    _html(
        f"""
<div class="pr-section">
  <div class="l"><span class="kicker">{html.escape(kicker)}</span>
  <span class="title">{html.escape(title)}</span></div>
  <span class="meta">{html.escape(meta)}</span>
</div>
"""
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def _detected_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    scores = np.asarray(result["scores"], dtype=float)
    names = list(result["tags"])
    indices = np.asarray(result["pred_idx"], dtype=int)
    order = sorted(indices.tolist(), key=lambda i: scores[i], reverse=True)
    return [
        {
            "rank": rank + 1,
            "tag": names[index],
            "score": float(scores[index]),
            "pct": float(scores[index] * 100.0),
            "detected": True,
        }
        for rank, index in enumerate(order)
    ]


def _score_table(
    rows: List[Dict[str, Any]],
    title: str,
    top_tag: Optional[str] = None,
    include_state: bool = False,
) -> None:
    body = []
    for row in rows:
        bar_class = "pr-bar top" if row["tag"] == top_tag else "pr-bar"
        state_cell = ""
        if include_state:
            state_cell = (
                f"<td>{status_chip('DETECTED', 'ok') if row['detected'] else status_chip('BELOW', '')}</td>"
            )
        body.append(
            f"<tr><td class='rank'>{row['rank']:02d}</td>"
            f"<td class='tag'>{html.escape(str(row['tag']))}</td>"
            f"<td class='bar-cell'><div class='{bar_class}'>"
            f"<span style='width:{min(100.0, max(1.0, row['pct'])):.1f}%'></span></div></td>"
            f"<td class='pct'>{row['pct']:.1f}%</td>{state_cell}</tr>"
        )
    state_header = "<th>State</th>" if include_state else ""
    count = len(rows)
    _html(
        f"""
<div class="pr-table-wrap">
  <div class="pr-table-head"><span>{html.escape(title)}</span>
  <span class="ms-table-count">{count}</span></div>
  <div class="pr-table-scroll">
    <table class="pr-table">
      <thead><tr><th>#</th><th>Tag</th><th class="bar-cell">Confidence</th>
      <th style="text-align:right">Score</th>{state_header}</tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
  </div>
</div>
"""
    )


def _plot(fig: go.Figure, height: int) -> None:
    fig = style_figure(fig, height=height)
    fig.update_layout(
        font=dict(family=SANS_STACK, size=12, color=P["text_2"]),
        margin=dict(l=118, r=34, t=18, b=38),
    )
    fig.update_xaxes(tickfont=dict(family=MONO_STACK, size=10.5, color=P["muted"]))
    fig.update_yaxes(tickfont=dict(family=MONO_STACK, size=10.5, color=P["text_2"]))
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )


def _confidence_chart(rows: List[Dict[str, Any]], thresholds: np.ndarray) -> None:
    top = rows[:15]
    ordered = list(reversed(top))
    top_tag = rows[0]["tag"] if rows else None
    values = [row["pct"] for row in ordered]
    labels = [row["tag"] for row in ordered]
    colors = [P["amber"] if tag == top_tag else P["cyan"] for tag in labels]
    threshold = float(np.mean(thresholds)) * 100 if thresholds.size else 50.0

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{value:.0f}%" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y} · %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=P["red"],
        line_width=1,
        opacity=0.7,
    )
    fig.add_annotation(
        x=threshold, y=1.0, yref="paper", text=f"threshold {threshold:.0f}%",
        showarrow=False, font=dict(family=MONO_STACK, size=9, color=P["red"]),
        xanchor="left", yanchor="bottom",
    )
    fig.update_xaxes(range=[0, 108], title_text="Confidence (%)", showgrid=True)
    fig.update_yaxes(title_text=None, automargin=True)
    fig.update_layout(showlegend=False)
    _plot(fig, height=max(220, 30 * len(top) + 70))


def _top_scores(rows_all: List[Dict[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
    return rows_all[:limit]


def _all_score_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    scores = np.asarray(result["scores"], dtype=float)
    names = list(result["tags"])
    detected = set(np.asarray(result["pred_idx"], dtype=int).tolist())
    order = np.argsort(scores)[::-1]
    rows = []
    for rank, index in enumerate(order.tolist(), start=1):
        rows.append(
            {
                "rank": rank,
                "tag": names[index],
                "score": float(scores[index]),
                "pct": float(scores[index] * 100.0),
                "detected": index in detected,
            }
        )
    return rows


def _download_report(result: Dict[str, Any], detected: List[Dict[str, Any]]) -> None:
    timestamp = result["timestamp"]
    report = {
        "model": "RAM++ (ram_plus · Swin-Large)",
        "input_file": result.get("filename", ""),
        "image_sha256": result.get("image_hash", ""),
        "image_size": result.get("image_size"),
        "run_id": result.get("run_id", ""),
        "timestamp_utc": timestamp.isoformat(),
        "device": result.get("device", ""),
        "latency_ms": round(float(result.get("latency_ms", 0.0)), 2),
        "threshold": _threshold_summary(
            np.asarray(result.get("thresholds", [0.5]), dtype=float)
        )[0],
        "detected_tags": [
            {"tag": row["tag"], "confidence_pct": round(row["pct"], 3)}
            for row in detected
        ],
        "top_scores": [
            {"tag": row["tag"], "confidence_pct": round(row["pct"], 3), "detected": row["detected"]}
            for row in _top_scores(_all_score_rows(result), limit=25)
        ],
    }
    json_text = json.dumps(report, indent=2)
    csv_text = pd.DataFrame(
        [{"rank": row["rank"], "tag": row["tag"], "confidence_pct": round(row["pct"], 3)} for row in detected]
    ).to_csv(index=False)

    col_json, col_csv = st.columns(2)
    with col_json:
        st.download_button(
            "Download JSON report",
            data=json_text,
            file_name=f"rampp_probe_{result.get('run_id', 'run')}.json",
            mime="application/json",
            key="tyoi_v2_download_json",
            use_container_width=True,
        )
    with col_csv:
        st.download_button(
            "Download tag CSV",
            data=csv_text,
            file_name=f"rampp_probe_{result.get('run_id', 'run')}.csv",
            mime="text/csv",
            key="tyoi_v2_download_csv",
            use_container_width=True,
        )


def _render_results(result: Dict[str, Any]) -> None:
    thresholds = np.asarray(result.get("thresholds", [0.5]), dtype=float)
    detected = _detected_rows(result)
    all_rows = _all_score_rows(result)
    timestamp = result["timestamp"]
    run_id = result.get("run_id", "—")
    latency = float(result.get("latency_ms", 0.0))
    top_overall = all_rows[0] if all_rows else None
    top_detected = detected[0] if detected else None

    _section_head(
        "03 / Tag analysis",
        "Recognized tags",
        f"run {run_id} · {timestamp.strftime('%H:%M:%S')} UTC · {latency:.0f} ms",
    )

    threshold_value, threshold_sub = _threshold_summary(thresholds)
    if top_detected:
        top_value = f"{top_detected['pct']:.1f}%"
        top_sub = str(top_detected["tag"])
    elif top_overall:
        top_value = f"{top_overall['pct']:.1f}%"
        top_sub = f"nearest · {top_overall['tag']}"
    else:
        top_value, top_sub = "—", "no scores"

    mean_detected = (
        float(np.mean([row["score"] for row in detected])) * 100 if detected else None
    )
    _html(
        "<div class='pr-metrics'>"
        + _metric(
            "Tags detected",
            f"{len(detected)}",
            f"of {len(result.get('tags', [])):,} vocabulary tags",
        )
        + _metric("Top confidence", top_value, top_sub)
        + _metric(
            "Mean confidence",
            f"{mean_detected:.1f}%" if mean_detected is not None else "—",
            "across detected tags" if detected else "no tags detected",
        )
        + _metric("Threshold", threshold_value, threshold_sub)
        + "</div>"
    )

    if detected:
        table_col, chart_col = st.columns([1.18, 1], gap="medium")
        with table_col:
            _score_table(
                detected,
                "Detected tags · sorted by confidence",
                top_tag=detected[0]["tag"],
            )
        with chart_col:
            _confidence_chart(detected, thresholds)
            st.caption(
                "Sigmoid probability per detected tag. The dashed rule marks the "
                "per-tag decision threshold."
            )
    else:
        _html(
            """
<div class="pr-empty">
  <div class="glyph">∅</div>
  <div><div class="t">No tags crossed the decision threshold for this image.</div>
  <div class="d">RAM++ scored every vocabulary tag below its per-tag sigmoid cutoff.
  Inspect the nearest candidates below, or try a clearer source image.</div></div>
</div>
"""
        )
        st.write("")
        with st.expander("Nearest candidates", expanded=True):
            _score_table(
                _top_scores(all_rows, limit=8),
                "Highest-scoring tags · below threshold",
                top_tag=top_overall["tag"] if top_overall else None,
                include_state=True,
            )
            st.caption("These tags were not detected. Scores are shown for diagnostics only.")

    with st.expander("Full model score distribution · top 20", expanded=False):
        _score_table(
            _top_scores(all_rows, limit=20),
            "Top 20 vocabulary scores",
            top_tag=top_overall["tag"] if top_overall else None,
            include_state=True,
        )
        st.caption(
            "Detected means the tag crossed its per-tag threshold; below means it did not."
        )

    st.write("")
    _download_report(result, detected)


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
def _render_batch_probe(run_inference, archive: bool) -> None:
    if archive:
        uploaded = st.file_uploader("Image ZIP archive", type=["zip"], key="tyoi_batch_zip")
        selected = uploaded is not None
    else:
        uploaded = st.file_uploader(
            "Source images", type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True, key="tyoi_batch_images",
        )
        selected = bool(uploaded)
    st.caption(
        "Up to 100 images, 20 MB per image, with dimensions from 16 to 8192 pixels. "
        "ZIP contents are inspected and never extracted to disk."
    )

    entries, unsupported = [], []
    if selected:
        try:
            entries, unsupported = batch_sources(uploaded, archive)
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            st.error(f"Cannot read image input: {exc}")
    if unsupported:
        st.warning(f"Skipped {len(unsupported)} non-image ZIP entries: {', '.join(unsupported[:5])}")
    if entries:
        st.info(f"{len(entries)} image(s) ready for sequential inference.")

    digest = hashlib.sha256()
    digest.update(b"zip" if archive else b"images")
    for name, raw in entries:
        digest.update(len(name.encode("utf-8")).to_bytes(8, "big"))
        digest.update(name.encode("utf-8"))
        digest.update(hashlib.sha256(raw).digest())
    fingerprint = digest.hexdigest()
    state = st.session_state.get("tyoi_batch_state")
    if not isinstance(state, dict) or state.get("fingerprint") != fingerprint:
        state = {"fingerprint": fingerprint, "results": [], "errors": []}
        st.session_state["tyoi_batch_state"] = state

    if st.button("Run batch recognition", key="tyoi_batch_run", type="primary", disabled=not entries):
        state["results"] = []
        state["errors"] = []
        with st.spinner(f"Running RAM++ on {len(entries)} image(s)..."):
            for name, raw in entries:
                try:
                    validation = validate_image_input(raw, name)
                    if not validation.valid or validation.rgb_image is None:
                        raise ValueError(validation.error or "Image validation returned no image.")
                    image = validation.rgb_image
                    result = run_inference(image)
                    result["timestamp"] = datetime.now(timezone.utc)
                    result["filename"] = name
                    result["image_hash"] = hashlib.sha256(raw).hexdigest()
                    result["image_size"] = [image.width, image.height]
                    result["run_id"] = hashlib.sha256(
                        f"{result['image_hash']}:{result['timestamp'].isoformat()}".encode("utf-8")
                    ).hexdigest()[:8].upper()
                    state["results"].append(result)
                except Exception as exc:
                    state["errors"].append(f"{name}: {exc}")
        st.session_state["tyoi_batch_state"] = state

    for error in state["errors"]:
        st.error(f"Image processing failed: {error}")
    results = state["results"]
    if results:
        st.success(f"Processed {len(results)} image(s); {len(state['errors'])} failed.")
        rows = [
            {"Image": r["filename"], "Detected tags": ", ".join(r["tags"][int(i)] for i in r["pred_idx"])}
            for r in results
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        chosen = st.selectbox(
            "Inspect image result", range(len(results)),
            format_func=lambda i: f"{i + 1}. {results[i]['filename']}",
            key="tyoi_batch_selected",
        )
        _render_results(results[chosen])


def render_probe_workspace(run_inference: Callable[[Image.Image], Dict[str, Any]]) -> None:
    """Render the RAM++ probe for individual or multiple images."""
    _inject_css()
    workspace_header(
        "Test Your Own Image",
        "Test Your Own Image",
        "Upload one or more images, normalize them to the RAM++ 384×384 input, "
        "and inspect detected tags with their calibrated confidence.",
    )

    with st.container(key=_SCOPE_KEY):
        input_mode = st.radio(
            "Input mode", ["Single image", "Multiple images", "ZIP archive"],
            horizontal=True, key="tyoi_input_mode",
        )
        if input_mode != "Single image":
            _render_batch_probe(run_inference, archive=input_mode == "ZIP archive")
            return

        rail_placeholder = st.empty()

        input_col, exec_col = st.columns([1.1, 0.9], gap="medium")

        uploaded = None
        uploaded_bytes = b""
        uploaded_name = ""
        image: Optional[Image.Image] = None
        image_hash: Optional[str] = None
        decode_error: Optional[str] = None

        with input_col:
            with st.container(border=True):
                _panel_head("01", "Source image", "JPG · PNG · WEBP")
                uploaded = st.file_uploader(
                    "Source image",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="tyoi_v2_upload",
                    label_visibility="collapsed",
                )

                if uploaded is not None:
                    uploaded_bytes, uploaded_name = kit.upload_bytes(uploaded)
                    image_hash = hashlib.sha256(uploaded_bytes).hexdigest()
                    try:
                        image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                    except Exception as exc:
                        decode_error = str(exc)
                        image = None

                    if image is not None:
                        resized = image.resize((384, 384))
                        media_left, media_right = st.columns(2)
                        with media_left:
                            _media_label("Source", _fmt_dimensions(image))
                            st.image(image, use_container_width=True)
                        with media_right:
                            _media_label("Model input", "384 × 384")
                            st.image(resized, use_container_width=True)

                        _kv_rows(
                            [
                                ("File", uploaded_name),
                                ("Size", _fmt_bytes(len(uploaded_bytes))),
                                ("Format", image.format or "RGB"),
                                ("SHA-256", image_hash[:16] + "…"),
                            ]
                        )
                        _html(
                            "<div class='pr-note'>Stored in this session only. "
                            "Inference runs on the local ModelShield runtime.</div>"
                        )
                    else:
                        st.error(f"Could not decode this image: {decode_error}")
                else:
                    _html(
                        """
<div class="pr-empty">
  <div class="glyph">▧</div>
  <div><div class="t">Awaiting source image.</div>
  <div class="d">Drop a photo into the field above. ModelShield will verify it,
  resize a preview to 384×384, and prepare the tensor for local RAM++ inference.</div></div>
</div>
"""
                    )
                    _html(
                        "<div class='pr-note'>Accepted: JPG, JPEG, PNG, WEBP · "
                        "multi-label tagging · no remote upload</div>"
                    )

        state = st.session_state.get(_STATE_KEY)
        if not isinstance(state, dict) or state.get("image_hash") != image_hash:
            state = {"image_hash": image_hash, "result": None, "error": None}
            st.session_state[_STATE_KEY] = state

        if image is not None and state.get("result"):
            result = state["result"]
            previous_size = result.get("image_size")
            if previous_size != [image.width, image.height]:
                state["result"] = None
                st.session_state[_STATE_KEY] = state

        result = state.get("result")
        error = state.get("error")

        with exec_col:
            with st.container(border=True):
                _panel_head("02", "Inference", "RAM++ · SWIN-L")
                threshold_display = (
                    _threshold_summary(np.asarray(result["thresholds"], dtype=float))[0]
                    if result
                    else "resolved on run"
                )
                _kv_rows(
                    [
                        ("Target", "RAM++ (ram_plus)"),
                        ("Backbone", "Swin-Large"),
                        ("Input", "384 × 384 · RGB"),
                        (
                            "Vocabulary",
                            f"{len(result.get('tags', [])):,} tags" if result else "resolved on run",
                        ),
                        ("Threshold", threshold_display),
                        ("Device", result.get("device", "auto") if result else "auto"),
                    ]
                )

                st.write("")
                run_clicked = st.button(
                    "Re-run recognition" if result else "Run RAM++ recognition",
                    type="primary",
                    key="tyoi_v2_run",
                    disabled=image is None,
                    use_container_width=True,
                )

                if run_clicked and image is not None:
                    with st.spinner("Executing RAM++ forward pass..."):
                        try:
                            computed = run_inference(image)
                            computed["timestamp"] = datetime.now(timezone.utc)
                            computed["filename"] = uploaded_name or "image"
                            computed["image_hash"] = image_hash or ""
                            computed["image_size"] = [image.width, image.height]
                            run_seed = f"{image_hash}:{computed['timestamp'].isoformat()}"
                            computed["run_id"] = hashlib.sha256(
                                run_seed.encode("utf-8")
                            ).hexdigest()[:8].upper()
                            state["result"] = computed
                            state["error"] = None
                            result = computed
                            error = None
                        except Exception as exc:
                            state["result"] = None
                            state["error"] = str(exc)
                            result = None
                            error = str(exc)
                        st.session_state[_STATE_KEY] = state

                if error:
                    st.error(f"RAM++ could not process this image: {error}")
                    st.caption(
                        "Confirm the RAM++ checkpoint is installed and the admission "
                        "gate has cleared it, then try again."
                    )
                elif result:
                    latency_chip = chip(f"{float(result.get('latency_ms', 0.0)):.0f} ms")
                    run_strip = (
                        f"<div class='pr-run-strip'>{chip('complete', 'green', True)}"
                        f"{chip('run ' + str(result.get('run_id', '—')))}"
                        f"{latency_chip}{chip(str(result.get('device', 'auto')))}</div>"
                    )
                    st.markdown(run_strip, unsafe_allow_html=True)
                    st.caption(
                        f"Executed {result['timestamp'].strftime('%H:%M:%S')} UTC · "
                        f"{len(result.get('pred_idx', []))} tags detected"
                    )
                    if st.button(
                        "Clear run",
                        type="secondary",
                        key="tyoi_v2_clear",
                        use_container_width=True,
                    ):
                        st.session_state[_STATE_KEY] = {
                            "image_hash": image_hash,
                            "result": None,
                            "error": None,
                        }
                        st.rerun()
                else:
                    _html(
                        """
<div class="pr-empty">
  <div class="glyph">▸</div>
  <div><div class="t">Idle — awaiting execution.</div>
  <div class="d">The first run may take longer while RAM++ weights load.
  Subsequent runs reuse the cached model.</div></div>
</div>
"""
                    )
                    _html(
                        "<div class='pr-note'>Output is a multi-label tag set with "
                        "sigmoid confidences, not a single class prediction.</div>"
                    )

        with rail_placeholder.container():
            _render_rail(has_image=image is not None, has_result=result is not None)

        if result is not None and image is not None and not error:
            _render_results(result)
