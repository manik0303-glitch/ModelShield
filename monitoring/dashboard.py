"""Streamlit workspace for AI Model Runtime Monitoring."""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import random
import zipfile
from typing import Any, Callable, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

from blue_team.semantic_firewall.image_validation import validate_image_input
from monitoring.monitor import DRIFT_DISCLAIMER, MonitorConfig, RuntimeMonitor, get_monitor
from ui import workspace_kit as kit
from ui.image_upload import batch_sources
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


def _render_monitored_zip(run_inference: Callable[[Image.Image], Dict[str, Any]]) -> None:
    uploaded = st.file_uploader("Upload an image ZIP archive", type=["zip"], key="mon_live_zip")
    st.caption(
        "Up to 100 images, 20 MB per image, with dimensions from 16 to 8192 pixels. "
        "ZIP contents are inspected and never extracted to disk."
    )
    entries, unsupported = [], []
    fingerprint = None
    if uploaded is not None:
        try:
            raw, _ = kit.upload_bytes(uploaded)
            fingerprint = hashlib.sha256(raw).hexdigest()
            entries, unsupported = batch_sources(uploaded, archive=True)
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            st.error(f"Cannot read image ZIP: {exc}")
    if unsupported:
        st.warning(f"Skipped {len(unsupported)} non-image ZIP entries: {', '.join(unsupported[:5])}")
    if entries:
        st.info(f"{len(entries)} image(s) ready for sequential monitored inference.")

    state = st.session_state.get("mon_zip_state")
    if not isinstance(state, dict) or state.get("fingerprint") != fingerprint:
        state = {"fingerprint": fingerprint, "results": [], "errors": []}
        st.session_state["mon_zip_state"] = state

    if st.button("Run monitored ZIP inference", key="mon_zip_run", disabled=not entries):
        state["results"] = []
        state["errors"] = []
        with st.spinner(f"Running and recording {len(entries)} image(s)..."):
            for name, raw in entries:
                try:
                    validation = validate_image_input(raw, name)
                    if not validation.valid or validation.rgb_image is None:
                        raise ValueError(validation.error or "Image validation returned no image.")
                    result = run_inference(validation.rgb_image)
                    tags = [result["tags"][int(i)] for i in result["pred_idx"]]
                    state["results"].append({"Image": name, "Detected tags": ", ".join(tags) or "(none detected)"})
                except Exception as exc:
                    state["errors"].append(f"{name}: {exc}")
        st.session_state["mon_zip_state"] = state

    for error in state["errors"]:
        st.error(f"Image processing failed: {error}")
    if state["results"]:
        st.success(f"Processed {len(state['results'])} image(s); {len(state['errors'])} failed.")
        st.dataframe(pd.DataFrame(state["results"]), use_container_width=True, hide_index=True)


def render_runtime_monitoring(run_inference: Callable[[Image.Image], Dict[str, Any]]) -> None:
    live_monitor = get_monitor()
    traffic_view = st.radio(
        "Monitoring traffic", ["Live requests", "Demo traffic"],
        horizontal=True, key="mon_traffic_view",
    )
    if traffic_view == "Demo traffic":
        if "mon_demo_monitor" not in st.session_state:
            st.session_state["mon_demo_monitor"] = RuntimeMonitor(MonitorConfig(
                baseline_size=live_monitor.config.baseline_size,
                window_size=live_monitor.config.window_size,
                min_window_for_drift=live_monitor.config.min_window_for_drift,
                persist=False, allow_demo_events=True, forward_severities=set(),
            ))
        monitor = st.session_state["mon_demo_monitor"]
        st.warning("Demo view: traffic is synthetic and is not forwarded to incident response.")
    else:
        monitor = live_monitor
        st.caption(
            "Live metrics exclude recorded demo traffic. Historical alerts without verified "
            "traffic provenance are excluded from this view; stored records are unchanged."
        )
    cfg = monitor.config

    kit.inject_css()
    workspace_header(
        "Runtime Monitoring", "AI Model Runtime Monitoring",
        "Observe the deployed RAM++ model for unusual operational or behavioural change: "
        "tag distributions, latency, errors, volume, availability and input shift.",
    )
    _snap_prev = monitor.snapshot()
    _has_traffic = _snap_prev["operational"]["total_requests"] > 0
    kit.workflow_rail(
        ("Collect", "Baseline", "Evaluate", "Review"),
        ("done", "done", "done", "active") if _has_traffic else ("active", "idle", "idle", "idle"),
        ("requests recorded", "learned", "thresholds checked", "review ready") if _has_traffic
        else ("awaiting traffic", "pending", "pending", "pending"),
    )
    st.info(
        "Inferences from **Test Your Own Image** and the live upload below are recorded automatically. "
        + DRIFT_DISCLAIMER
    )

    if traffic_view == "Live requests":
        with st.container(border=True):
            kit.panel_head("00", "Run live requests", "RAM++ · image or ZIP")
            input_mode = st.radio(
                "Live request input", ["Single image", "ZIP archive"],
                horizontal=True, key="mon_input_mode",
            )
            if input_mode == "ZIP archive":
                _render_monitored_zip(run_inference)
            else:
                uploaded = st.file_uploader(
                    "Upload an image for monitored inference",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="mon_live_upload",
                )
                if st.button("Run monitored inference", key="mon_live_run", disabled=uploaded is None):
                    try:
                        image_bytes, filename = kit.upload_bytes(uploaded)
                        with Image.open(io.BytesIO(image_bytes)) as source_image:
                            image = source_image.convert("RGB")
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        st.error(f"Could not process the uploaded image: {exc}")
                    else:
                        try:
                            with st.spinner("Running and recording RAM++ inference..."):
                                result = run_inference(image)
                            tags = [result["tags"][int(i)] for i in result["pred_idx"]]
                            st.success(f"Recorded live inference for {filename}.")
                            st.write("Tags:", ", ".join(tags) if tags else "(none detected)")
                        except Exception as exc:
                            st.error(f"Monitored inference failed: {exc}")

    # ------------------------------------------------------------ controls
    with st.container(border=True):
        kit.panel_head("01", "Monitoring controls", "live traffic · demo mode")
        c1, c2 = st.columns(2)
        if c1.button("Re-check thresholds", key="mon_evaluate"):
            monitor.evaluate()
        if c2.button("Reset baseline", key="mon_reset_baseline",
                     help="Discards recorded requests and learns a new baseline from upcoming traffic."):
            monitor.reset_baseline()
        if traffic_view == "Demo traffic":
            demo_mode = st.selectbox("Demo traffic", ["Stable", "With drift"], key="mon_demo_mode")
            if st.button("Load demo traffic", key="mon_load_demo"):
                monitor.clear()
                _load_demo_traffic(monitor, drift=demo_mode == "With drift")
        if st.button("Clear all data", key="mon_clear"):
            monitor.clear()
            st.rerun()

    snap = monitor.snapshot()
    op, dr = snap["operational"], snap["drift"]
    done, need = snap["baseline_progress"]

    if op["total_requests"] == 0:
        kit.empty_state(
            "▸",
            "No requests recorded yet.",
            "Upload an image above or run Test Your Own Image to record live requests." if traffic_view == "Live requests"
            else "Load demo traffic to explore the demo view.",
        )
        return

    # ------------------------------------------------------------ operational
    kit.section_head("02 / Operations", "Operational health", f"{op['total_requests']} requests recorded")
    kit.metrics_strip(
        [
            ("Requests recorded", str(op["total_requests"]), "successful + failed", ""),
            ("Latency p50", _fmt(op["latency_p50_ms"], ".0f", " ms"), "median request", ""),
            ("Latency p95", _fmt(op["latency_p95_ms"], ".0f", " ms"), f"alert above {cfg.latency_p95_ms:.0f} ms", "amber"),
            ("Error rate", _fmt(None if op["error_rate"] is None else op["error_rate"] * 100, ".1f", "%"), f"alert above {cfg.error_rate:.0%}", "red"),
            ("Since last request", _fmt(op["seconds_since_last_request"], ".0f", " s"), f"alert above {cfg.availability_gap_s:.0f} s", ""),
        ],
        columns=5,
    )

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
    kit.section_head("03 / Drift", "Behavioural and input drift", "baseline-relative")
    if not dr["baseline_ready"]:
        st.progress(min(done / need, 1.0), text=f"Learning baseline: {done}/{need} successful requests")
    elif dr["tag_jsd"] is None:
        st.info(f"Baseline ready. Need {cfg.min_window_for_drift} requests after it to compare "
                f"({dr['recent_count']} so far).")
    else:
        kit.metrics_strip(
            [
                ("Tag distribution JSD", _fmt(dr["tag_jsd"]), f"alert above {cfg.tag_jsd}", "amber"),
                ("Tags/image shift (z)", _fmt(dr["tag_count_z"], "+.1f"), f"alert beyond ±{cfg.tag_count_z}", ""),
                ("Input brightness shift (z)", _fmt(dr["input_mean_z"], "+.1f"), "preprocessed tensor", ""),
                ("Input contrast shift (z)", _fmt(dr["input_std_z"], "+.1f"), "preprocessed tensor", ""),
            ]
        )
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
    kit.section_head("04 / Alerts", "Alert log", "severity-filtered")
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
    if traffic_view == "Live requests":
        st.caption(
            f"Severities {sorted(cfg.forward_severities)} are queued for Incident Response triage at "
            f"`{monitor.incident_queue_path}`."
        )

    # ------------------------------------------------------------ downloads
    with st.expander("Export"):
        st.download_button("Download alerts (JSON)", data=pd.DataFrame(monitor.alerts()).to_json(orient="records"),
                           file_name="modelshield_runtime_alerts.json", mime="application/json")
        if traffic_view == "Live requests" and monitor.incident_queue_path.is_file():
            st.caption("The historical incident queue may include alerts of unknown or demo origin.")
            st.download_button("Download incident triage queue (JSONL)",
                               data=monitor.incident_queue_path.read_bytes(),
                               file_name="modelshield_incident_queue.jsonl", mime="application/jsonl")
