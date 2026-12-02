"""Shared Mission Control building blocks for workspace upgrades.

The kit mirrors the approved Test Your Own Image language: near-black canvas,
hairline panels, IBM Plex typography, amber/cyan status accents and larger,
more readable body copy. All component classes are prefixed ``wk-`` so feature
modules can compose them without colliding with the base theme or with the
scoped ``pr-*`` classes used by the probe workspace.

These helpers only render markup and charts. They never touch evaluation logic.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from ui.theme import (
    MONO_STACK,
    P,
    SANS_STACK,
    chip,
    status_chip,
    style_figure,
)


def markup(source: str) -> None:
    """Render component HTML without Markdown treating indented lines as code."""
    cleaned = "\n".join(line.strip() for line in source.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


_CSS = """
.wk-rail {
  display:grid; grid-template-columns:repeat(var(--wk-cols,4),minmax(0,1fr));
  border:1px solid var(--ms-border); background:var(--ms-panel);
  margin:2px 0 12px 0;
}
.wk-step {
  padding:9px 12px 11px; border-right:1px solid var(--ms-border);
  display:grid; gap:3px; position:relative; min-width:0;
}
.wk-step:last-child { border-right:0; }
.wk-step .no {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.12em;
  color:var(--ms-dim);
}
.wk-step .label {
  font-size:12px; font-weight:600; color:var(--ms-text-2);
  letter-spacing:.005em; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis;
}
.wk-step .state {
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim);
}
.wk-step::after {
  content:""; position:absolute; left:12px; right:12px; bottom:0;
  height:2px; background:transparent;
}
.wk-step.active { background:var(--ms-panel-hi); }
.wk-step.active::after { background:var(--ms-accent); }
.wk-step.active .label { color:var(--ms-text); }
.wk-step.active .state { color:var(--ms-accent); }
.wk-step.done .no, .wk-step.done .state { color:var(--ms-green); }
.wk-step.done .label { color:var(--ms-text-2); }
.wk-step.error::after { background:var(--ms-red); }
.wk-step.error .state, .wk-step.error .no { color:var(--ms-red); }

.wk-head {
  display:flex; align-items:center; justify-content:space-between;
  gap:10px; padding:0 0 8px 0; margin:0 0 10px 0;
  border-bottom:1px solid var(--ms-border);
}
.wk-head-l { display:flex; align-items:baseline; gap:8px; min-width:0; }
.wk-code {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.12em;
  color:var(--ms-accent); flex:none;
}
.wk-title {
  font-size:13px; font-weight:600; color:var(--ms-text);
  letter-spacing:-.005em; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis;
}
.wk-meta {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.05em;
  text-transform:uppercase; color:var(--ms-dim); white-space:nowrap;
}

.wk-media-label {
  display:flex; justify-content:space-between; gap:8px;
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim); margin:2px 0 5px 0;
}
.wk-media-label b { color:var(--ms-text-2); font-weight:500; }

.wk-kv { margin-top:10px; border-top:1px solid var(--ms-border); }
.wk-kv-row {
  display:flex; justify-content:space-between; gap:14px; padding:6px 0;
  border-bottom:1px solid rgba(255,255,255,.035);
}
.wk-kv-row:last-child { border-bottom:0; }
.wk-kv .k {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim);
}
.wk-kv .v {
  font-family:var(--ms-mono); font-size:11px; color:var(--ms-text-2);
  text-align:right; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; max-width:65%;
}

.wk-metrics {
  display:grid; grid-template-columns:repeat(var(--wk-metric-cols,4),minmax(0,1fr));
  gap:8px; margin:2px 0 12px 0;
}
.wk-metric {
  border:1px solid var(--ms-border); border-top:2px solid var(--ms-accent);
  background:var(--ms-panel); padding:10px 12px 11px; min-height:82px;
}
.wk-metric .k {
  display:flex; align-items:center; gap:6px; font-family:var(--ms-mono);
  font-size:9px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ms-muted);
}
.wk-metric .k::before {
  content:""; width:5px; height:5px; background:var(--ms-accent); flex:none;
}
.wk-metric .v {
  font-family:var(--ms-mono); font-size:1.5rem; font-weight:600;
  color:var(--ms-text); line-height:1.2; margin-top:5px;
}
.wk-metric .s {
  font-family:var(--ms-mono); font-size:9.5px; color:var(--ms-dim);
  margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}
.wk-metric.tone-red { border-top-color:var(--ms-red); }
.wk-metric.tone-red .k::before { background:var(--ms-red); }
.wk-metric.tone-amber { border-top-color:var(--ms-amber); }
.wk-metric.tone-amber .k::before { background:var(--ms-amber); }
.wk-metric.tone-green { border-top-color:var(--ms-green); }
.wk-metric.tone-green .k::before { background:var(--ms-green); }
.wk-metric.tone-cyan { border-top-color:var(--ms-cyan); }
.wk-metric.tone-cyan .k::before { background:var(--ms-cyan); }

.wk-table-wrap {
  border:1px solid var(--ms-border); background:var(--ms-panel);
}
.wk-table-head {
  display:flex; align-items:center; justify-content:space-between; gap:10px;
  padding:8px 12px; background:var(--ms-panel-hi);
  border-bottom:1px solid var(--ms-border); font-family:var(--ms-mono);
  font-size:9.5px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ms-muted);
}
.wk-table-scroll { max-height:390px; overflow:auto; }
table.wk-table {
  width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums;
}
.wk-table thead th {
  position:sticky; top:0; z-index:1; background:var(--ms-panel-hi);
  color:var(--ms-muted); font-family:var(--ms-mono); font-size:9px;
  letter-spacing:.09em; text-transform:uppercase; font-weight:500;
  text-align:left; padding:7px 12px; border-bottom:1px solid var(--ms-border);
  white-space:nowrap;
}
.wk-table tbody td {
  padding:8px 12px; border-bottom:1px solid rgba(34,46,55,.65);
  font-size:12px; color:var(--ms-text-2); vertical-align:middle;
}
.wk-table tbody tr:last-child td { border-bottom:0; }
.wk-table tbody tr:hover { background:var(--ms-panel-hi); }
.wk-table .rank {
  font-family:var(--ms-mono); font-size:10px; color:var(--ms-dim);
  width:44px;
}
.wk-table .tag { color:var(--ms-text); font-weight:500; white-space:nowrap; }
.wk-table .bar-cell { width:42%; min-width:140px; }
.wk-bar {
  height:5px; background:var(--ms-bg); border:1px solid var(--ms-border);
  position:relative;
}
.wk-bar > span {
  position:absolute; left:0; top:0; bottom:0;
  background:linear-gradient(90deg,rgba(92,200,215,.5),var(--ms-cyan));
}
.wk-bar.top > span {
  background:linear-gradient(90deg,rgba(232,163,61,.5),var(--ms-amber));
}
.wk-bar.red > span {
  background:linear-gradient(90deg,rgba(255,92,92,.45),var(--ms-red));
}
.wk-table .pct {
  font-family:var(--ms-mono); font-size:11.5px; color:var(--ms-text);
  text-align:right; white-space:nowrap; width:82px;
}
.wk-table .num {
  font-family:var(--ms-mono); font-size:11.5px; color:var(--ms-text);
  text-align:right; white-space:nowrap;
}

.wk-section {
  display:flex; align-items:flex-end; justify-content:space-between;
  gap:14px; margin:18px 0 10px 0; padding-top:14px;
  border-top:1px solid var(--ms-border);
}
.wk-section .l { display:flex; flex-direction:column; gap:3px; min-width:0; }
.wk-section .kicker {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.14em;
  text-transform:uppercase; color:var(--ms-accent);
}
.wk-section .title {
  font-size:1.15rem; font-weight:600; color:var(--ms-text);
  letter-spacing:-.01em;
}
.wk-section .meta {
  font-family:var(--ms-mono); font-size:10px; color:var(--ms-dim);
  text-align:right;
}

.wk-empty {
  border:1px dashed var(--ms-border-hi); background:var(--ms-panel);
  padding:16px 16px 15px 16px; display:flex; gap:13px;
  align-items:flex-start;
}
.wk-empty .glyph {
  font-family:var(--ms-mono); font-size:18px; color:var(--ms-dim);
  line-height:1.1; flex:none;
}
.wk-empty .t {
  font-size:13px; font-weight:600; color:var(--ms-text-2);
  margin-bottom:3px;
}
.wk-empty .d {
  font-size:12px; color:var(--ms-muted); line-height:1.55;
}

.wk-note {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.04em;
  color:var(--ms-dim); margin-top:8px; line-height:1.55;
}

.wk-run-strip { display:flex; flex-wrap:wrap; gap:6px; margin:4px 0 10px 0; }

.wk-tagcloud { display:flex; flex-wrap:wrap; gap:5px; margin:2px 0 10px 0; }
.wk-tagcloud .ms-chip { font-size:10px; padding:3px 8px; }

.wk-pair {
  display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
  gap:10px; margin:8px 0 4px 0;
}
.wk-pair .cell {
  border:1px solid var(--ms-border); background:var(--ms-panel);
  padding:10px 12px;
}
.wk-pair .k {
  font-family:var(--ms-mono); font-size:9.5px; letter-spacing:.1em;
  text-transform:uppercase; color:var(--ms-muted); margin-bottom:4px;
}
.wk-pair .v { font-size:13px; color:var(--ms-text); font-weight:500; }
.wk-pair .s { font-size:11px; color:var(--ms-dim); margin-top:2px; }

@media (max-width:1100px) {
  .wk-metrics { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
@media (max-width:900px) {
  .wk-rail { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .wk-step:nth-child(2) { border-right:0; }
  .wk-step:nth-child(-n+2) { border-bottom:1px solid var(--ms-border); }
  .wk-section { flex-direction:column; align-items:flex-start; gap:6px; }
  .wk-section .meta { text-align:left; }
  .wk-pair { grid-template-columns:1fr; }
}
"""


def inject_css() -> None:
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def panel_head(code: str, title: str, meta: str = "") -> None:
    meta_html = f'<span class="wk-meta">{html.escape(meta)}</span>' if meta else ""
    markup(
        f"""
<div class="wk-head">
  <div class="wk-head-l"><span class="wk-code">{html.escape(code)}</span>
  <span class="wk-title">{html.escape(title)}</span></div>
  {meta_html}
</div>
"""
    )


def workflow_rail(
    labels: Sequence[str],
    states: Sequence[str],
    notes: Sequence[str],
) -> None:
    count = max(1, len(labels))
    steps = "".join(
        f"""
<div class="wk-step {html.escape(state)}">
  <span class="no">{i + 1:02d}</span>
  <span class="label">{html.escape(str(label))}</span>
  <span class="state">{html.escape(str(note))}</span>
</div>
"""
        for i, (label, state, note) in enumerate(zip(labels, states, notes))
    )
    markup(f'<div class="wk-rail" style="--wk-cols:{count}">{steps}</div>')


def kv_rows(rows: Iterable[Tuple[Any, Any]]) -> None:
    body = "".join(
        f"<div class='wk-kv-row'><span class='k'>{html.escape(str(k))}</span>"
        f"<span class='v'>{html.escape(str(v))}</span></div>"
        for k, v in rows
    )
    markup(f"<div class='wk-kv'>{body}</div>")


def media_label(left: str, right: str) -> None:
    markup(
        f"<div class='wk-media-label'><b>{html.escape(left)}</b>"
        f"<span>{html.escape(right)}</span></div>"
    )


def _metric_card(label: str, value: str, sub: str, tone: str) -> str:
    tone_class = f" tone-{tone}" if tone else ""
    return (
        f"<div class='wk-metric{tone_class}'><div class='k'>{html.escape(label)}</div>"
        f"<div class='v'>{html.escape(value)}</div>"
        f"<div class='s'>{html.escape(sub)}</div></div>"
    )


def metrics_strip(items: Sequence[Sequence[str]], columns: int = 4) -> None:
    cards = "".join(
        _metric_card(str(item[0]), str(item[1]), str(item[2]) if len(item) > 2 else "",
                     str(item[3]) if len(item) > 3 else "")
        for item in items
    )
    markup(f'<div class="wk-metrics" style="--wk-metric-cols:{max(1, columns)}">{cards}</div>')


def section_head(kicker: str, title: str, meta: str = "") -> None:
    markup(
        f"""
<div class="wk-section">
  <div class="l"><span class="kicker">{html.escape(kicker)}</span>
  <span class="title">{html.escape(title)}</span></div>
  <span class="meta">{html.escape(meta)}</span>
</div>
"""
    )


def empty_state(glyph: str, title: str, description: str) -> None:
    markup(
        f"""
<div class="wk-empty">
  <div class="glyph">{html.escape(glyph)}</div>
  <div><div class="t">{html.escape(title)}</div>
  <div class="d">{html.escape(description)}</div></div>
</div>
"""
    )


def note(text: str) -> None:
    markup(f"<div class='wk-note'>{html.escape(text)}</div>")


def status_strip(chips: Sequence[str]) -> None:
    markup("<div class='wk-run-strip'>" + "".join(chips) + "</div>")


def tag_cloud(tags: Sequence[Any], limit: Optional[int] = None, tone: str = "") -> None:
    values = [str(tag) for tag in tags]
    shown = values[:limit] if limit else values
    chip_html = "".join(chip(value, tone) for value in shown)
    remaining = len(values) - len(shown)
    if remaining > 0:
        chip_html += chip(f"+{remaining} more")
    if chip_html:
        markup(f"<div class='wk-tagcloud'>{chip_html}</div>")


def _normalize_tag_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            normalized.append({"rank": rank, "tag": str(row), "pct": None, "detected": None})
            continue
        tag = row.get("tag", row.get("label", row.get("name", "")))
        pct = row.get("pct")
        if pct is None and row.get("score") is not None:
            try:
                pct = float(row["score"]) * 100.0
            except (TypeError, ValueError):
                pct = None
        normalized.append(
            {
                "rank": row.get("rank", rank),
                "tag": tag,
                "pct": float(pct) if pct is not None else None,
                "detected": row.get("detected"),
                "bar_tone": row.get("bar_tone", ""),
            }
        )
    return normalized


def score_table(
    rows: Sequence[Dict[str, Any]],
    title: str,
    meta: str = "",
    top_tag: Optional[str] = None,
    include_state: bool = False,
    max_height: int = 390,
    bar_tone: str = "",
) -> None:
    prepared = _normalize_tag_rows(rows)
    body: List[str] = []
    for row in prepared:
        tag = str(row["tag"])
        pct = row["pct"]
        tone = row.get("bar_tone") or bar_tone
        if tag == top_tag and not tone:
            tone = "top"
        bar_class = f"wk-bar {tone}".strip()
        width = min(100.0, max(1.0, pct)) if pct is not None else 0.0
        pct_text = f"{pct:.1f}%" if pct is not None else "—"
        state_cell = ""
        if include_state:
            detected = row.get("detected")
            if detected is None:
                state_cell = "<td>—</td>"
            else:
                state_cell = (
                    f"<td>{status_chip('DETECTED', 'ok') if detected else status_chip('BELOW', '')}</td>"
                )
        body.append(
            f"<tr><td class='rank'>{int(row['rank']):02d}</td>"
            f"<td class='tag'>{html.escape(tag)}</td>"
            f"<td class='bar-cell'><div class='{bar_class}'>"
            f"<span style='width:{width:.1f}%'></span></div></td>"
            f"<td class='pct'>{pct_text}</td>{state_cell}</tr>"
        )
    state_header = "<th>State</th>" if include_state else ""
    meta_html = f"<span>{html.escape(meta)}</span>" if meta else f"<span class='ms-table-count'>{len(prepared)}</span>"
    markup(
        f"""
<div class="wk-table-wrap">
  <div class="wk-table-head"><span>{html.escape(title)}</span>{meta_html}</div>
  <div class="wk-table-scroll" style="max-height:{int(max_height)}px">
    <table class="wk-table">
      <thead><tr><th>#</th><th>Tag</th><th class="bar-cell">Confidence</th>
      <th style="text-align:right">Score</th>{state_header}</tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
  </div>
</div>
"""
    )


def _num_class(column: Any, numeric: Sequence[str]) -> str:
    return " class='num'" if column in numeric else ""


def data_table(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    title: str,
    meta: str = "",
    max_height: int = 390,
    numeric_columns: Sequence[str] = (),
) -> None:
    numeric = set(numeric_columns)
    header = "".join(
        f"<th{_num_class(column, numeric)}>{html.escape(str(column))}</th>"
        for column in columns
    )
    body = "".join(
        "<tr>"
        + "".join(
            f"<td{_num_class(column, numeric)}>{html.escape(str(value))}</td>"
            for column, value in zip(columns, row)
        )
        + "</tr>"
        for row in rows
    )
    meta_html = (
        f"<span>{html.escape(meta)}</span>"
        if meta
        else f"<span class='ms-table-count'>{len(rows)} rows</span>"
    )
    markup(
        f"""
<div class="wk-table-wrap">
  <div class="wk-table-head"><span>{html.escape(title)}</span>{meta_html}</div>
  <div class="wk-table-scroll" style="max-height:{int(max_height)}px">
    <table class="wk-table"><thead><tr>{header}</tr></thead>
    <tbody>{body}</tbody></table>
  </div>
</div>
"""
    )


def pair(left_key: str, left_value: str, right_key: str, right_value: str,
         left_sub: str = "", right_sub: str = "") -> None:
    markup(
        f"""
<div class="wk-pair">
  <div class="cell"><div class="k">{html.escape(left_key)}</div>
  <div class="v">{html.escape(left_value)}</div>
  <div class="s">{html.escape(left_sub)}</div></div>
  <div class="cell"><div class="k">{html.escape(right_key)}</div>
  <div class="v">{html.escape(right_value)}</div>
  <div class="s">{html.escape(right_sub)}</div></div>
</div>
"""
    )


def plot(fig: go.Figure, height: int, left_margin: int = 44) -> None:
    fig = style_figure(fig, height=height)
    fig.update_layout(
        font=dict(family=SANS_STACK, size=12, color=P["text_2"]),
        margin=dict(l=left_margin, r=26, t=24, b=38),
    )
    fig.update_xaxes(tickfont=dict(family=MONO_STACK, size=10.5, color=P["muted"]))
    fig.update_yaxes(tickfont=dict(family=MONO_STACK, size=10.5, color=P["text_2"]))
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )


def fmt_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def upload_bytes(uploaded: Any) -> Tuple[bytes, str]:
    """Read a Streamlit upload or a path-like test double."""
    if hasattr(uploaded, "getvalue"):
        return uploaded.getvalue(), str(getattr(uploaded, "name", "image"))
    path = Path(uploaded)
    return path.read_bytes(), path.name


def fmt_dimensions(image: Image.Image) -> str:
    return f"{image.width} × {image.height} px"


def numeric_summary(values: Sequence[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return None, None, None
    return float(array.min()), float(array.mean()), float(array.max())


def bar_chart(
    frame: pd.DataFrame,
    title: str = "",
    height: int = 280,
    horizontal: bool = False,
    colors: Optional[Sequence[str]] = None,
    stacked: bool = False,
) -> None:
    fig = go.Figure()
    for i, column in enumerate(frame.columns):
        values = frame[column].tolist()
        color = colors[i] if colors and i < len(colors) else None
        if horizontal:
            fig.add_trace(
                go.Bar(
                    y=[str(index) for index in frame.index],
                    x=values,
                    name=str(column),
                    orientation="h",
                    marker_color=color,
                )
            )
        else:
            fig.add_trace(
                go.Bar(
                    x=[str(index) for index in frame.index],
                    y=values,
                    name=str(column),
                    marker_color=color,
                )
            )
    fig.update_layout(
        title=title,
        barmode="stack" if stacked else "group",
        showlegend=len(frame.columns) > 1,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
        margin=dict(l=44, r=20, t=50, b=44),
    )
    plot(fig, height=height, left_margin=44 if not horizontal else 120)
