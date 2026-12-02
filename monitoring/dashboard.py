"""Streamlit workspace for AI Model Runtime Monitoring."""
from __future__ import annotations

import datetime as _dt
import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from monitoring.monitor import DRIFT_DISCLAIMER, RuntimeMonitor, get_monitor
from ui.theme import render_plotly, render_table, style_figure, workspace_header

_SEV_ICON = {"info": "ℹ️", "medium": "🟡", "high": "🟠", "critical": "🔴"}


def _fmt(value, spec=".2f", suffix="", none="—"):
    return none if value is None else f"{value:{spec}}{suffix}"


def _load_demo_traffic(monitor: RuntimeMonitor, drift: bool) -> None:
    """Synthetic traffic, tagged source='demo', so the dashboard can be shown without a model."""
    import time

    rng = random.Random(7)
    vocab = ["person", "dog", "grass", "park", "car", "road", "building", "tree", "sky", "cat"]
    now = time.time()
    n_base = monitor.config.baseline_size
    total = n_base + monitor.config.window_size
    for i in range(total):
        shifted = drift and i >= n_base
        pool = ["night", "neon", "city", "street", "light"] + vocab[:2] if shifted else vocab[:6]
        tags = rng.sample(pool, k=min(len(pool), rng.randint(3, 5)))
        monitor.record(
            latency_ms=rng.gauss(900 if not shifted else 1400, 80),
            tags=tags,
            mean_conf=rng.uniform(0.7, 0.95),
            input_mean=rng.gauss(0.45 if not shifted else 0.15, 0.03),
            input_std=rng.gauss(0.25 if not shifted else 0.10, 0.02),
            ts=now - (total - i) * 2.0,
            source="demo",
        )


def render_runtime_monitoring() -> None:
    monitor = get_monitor()
    cfg = monitor.config

    workspace_header(
        "Runtime Monitoring", "AI Model Runtime Monitoring",
        "Observe the deployed RAM++ model for unusual operational or behavioural change: "
        "tag distributions, latency, errors, volume, availability and input shift.",
    )
    st.info(
        "Only **Test Your Own Image** inferences are recorded automatically. "
        + DRIFT_DISCLAIMER
    )

    # ------------------------------------------------------------ controls
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Re-check thresholds", key="mon_evaluate"):
        monitor.evaluate()
    if c2.button("Reset baseline", key="mon_reset_baseline",
                 help="Discards recorded requests and learns a new baseline from upcoming traffic."):
        monitor.reset_baseline()
    with c3:
        demo_mode = st.selectbox("Demo traffic", ["Stable", "With drift"], label_visibility="collapsed",
                                 key="mon_demo_mode")
    if c4.button("Load demo traffic", key="mon_load_demo"):
        monitor.clear()
        _load_demo_traffic(monitor, drift=demo_mode == "With drift")
        st.session_state["mon_demo_loaded"] = True

    if st.session_state.get("mon_demo_loaded") or any(e.source == "demo" for e in monitor.events()):
        st.warning("Dashboard contains **synthetic demo traffic**, not real model requests. "
                   "Use *Clear all data* before real monitoring.")
    if st.button("Clear all data", key="mon_clear"):
        monitor.clear()
        st.session_state.pop("mon_demo_loaded", None)
        st.rerun()

    snap = monitor.snapshot()
    op, dr = snap["operational"], snap["drift"]
    done, need = snap["baseline_progress"]

    if op["total_requests"] == 0:
        st.info("No requests recorded yet. Run **Test Your Own Image** or load demo traffic.")
        return

    # ------------------------------------------------------------ operational
    st.subheader("Operational health")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Requests recorded", op["total_requests"])
    m2.metric("Latency p50", _fmt(op["latency_p50_ms"], ".0f", " ms"))
    m3.metric("Latency p95", _fmt(op["latency_p95_ms"], ".0f", " ms"),
              help=f"Alert above {cfg.latency_p95_ms:.0f} ms")
    m4.metric("Error rate", _fmt(None if op["error_rate"] is None else op["error_rate"] * 100, ".1f", "%"),
              help=f"Alert above {cfg.error_rate:.0%}")
    gap = op["seconds_since_last_request"]
    m5.metric("Since last request", _fmt(gap, ".0f", " s"), help=f"Alert above {cfg.availability_gap_s:.0f} s")

    events = monitor.events()
    ok_events = [e for e in events if e.ok]
    if ok_events:
        fig = go.Figure(go.Scatter(
            x=[_dt.datetime.fromtimestamp(e.ts) for e in ok_events],
            y=[e.latency_ms for e in ok_events], mode="lines+markers", name="Latency (ms)"))
        fig.add_hline(y=cfg.latency_p95_ms, line_dash="dash", annotation_text="p95 threshold")
        fig.update_layout(title="Request latency", yaxis_title="ms")
        render_plotly(style_figure(fig, height=280))

    # ------------------------------------------------------------ drift
    st.subheader("Behavioural and input drift")
    if not dr["baseline_ready"]:
        st.progress(min(done / need, 1.0), text=f"Learning baseline: {done}/{need} successful requests")
    elif dr["tag_jsd"] is None:
        st.info(f"Baseline ready. Need {cfg.min_window_for_drift} requests after it to compare "
                f"({dr['recent_count']} so far).")
    else:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Tag distribution JSD", _fmt(dr["tag_jsd"]), help=f"Alert above {cfg.tag_jsd}")
        d2.metric("Tags/image shift (z)", _fmt(dr["tag_count_z"], "+.1f"), help=f"Alert beyond ±{cfg.tag_count_z}")
        d3.metric("Input brightness shift (z)", _fmt(dr["input_mean_z"], "+.1f"))
        d4.metric("Input contrast shift (z)", _fmt(dr["input_std_z"], "+.1f"))
        shift = dr["top_tag_shift"]
        if shift:
            fig = go.Figure()
            fig.add_bar(x=[s["tag"] for s in shift], y=[s["baseline"] for s in shift], name="Baseline")
            fig.add_bar(x=[s["tag"] for s in shift], y=[s["recent"] for s in shift], name="Recent")
            fig.update_layout(title="Tags with the largest frequency shift", barmode="group",
                              yaxis_title="Share of tag mentions")
            render_plotly(style_figure(fig, height=300))
        st.caption("Input statistics are computed on the model's preprocessed tensor. They indicate a shift "
                   "relative to this model's own early traffic, not against an external reference dataset.")

    # ------------------------------------------------------------ alerts
    st.subheader("Alerts")
    min_sev = st.selectbox("Minimum severity", ["info", "medium", "high", "critical"], key="mon_min_sev")
    alerts = monitor.alerts(min_sev)
    if not alerts:
        st.success("No alerts at this severity.")
    else:
        rows = [{
            "Time": _dt.datetime.fromtimestamp(a["ts"]).strftime("%Y-%m-%d %H:%M:%S"),
            "Severity": f"{_SEV_ICON.get(a['severity'], '')} {a['severity']}",
            "Signal": a["kind"], "Detail": a["message"],
            "Sent to IR triage": "yes" if a.get("forwarded") else "no",
        } for a in alerts[:100]]
        render_table(pd.DataFrame(rows), title="Alert log", max_rows=100)
    st.caption(
        f"Severities {sorted(cfg.forward_severities)} are queued for Incident Response triage at "
        f"`{monitor.incident_queue_path}`."
    )

    # ------------------------------------------------------------ downloads
    with st.expander("Export"):
        st.download_button("Download alerts (JSON)", data=pd.DataFrame(monitor.alerts()).to_json(orient="records"),
                           file_name="modelshield_runtime_alerts.json", mime="application/json")
        if monitor.incident_queue_path.is_file():
            st.download_button("Download incident triage queue (JSONL)",
                               data=monitor.incident_queue_path.read_bytes(),
                               file_name="modelshield_incident_queue.jsonl", mime="application/jsonl")
