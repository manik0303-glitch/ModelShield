"""
Cybersecurity Investigation Lab Visual Components for the ModelShield
RAM / RAM++ Security Regression Gate.

Provides dark-themed, high-clarity visual components:
  1. Model Identity Panels (Baseline vs Candidate)
  2. Horizontal Execution Pipeline Diagram
  3. Prominent Security Verdict Panel
  4. Interactive Altair Comparative Analytics
  5. Tag Impact Explorer (Shared / Lost / New tags)
  6. Per-Image Forensic Inspection with Perturbation Statistics
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from evaluation.regression_gate import (
    EvaluationSnapshot,
    GateVerdict,
    MetricStatus,
    RegressionGateResult,
)


# ── Cyber-Lab Theme Palette ─────────────────────────────────────────────────
_BG_CARD = "#0e1419"
_BG_SUB = "#121a21"
_BORDER = "#222e37"
_TEXT_PRIMARY = "#e7eef3"
_TEXT_MUTED = "#8394a1"
_ACCENT_CYAN = "#5cc8d7"
_PASS_GREEN = "#46c46f"
_WARN_AMBER = "#e8a33d"
_FAIL_RED = "#ff5c5c"


def _altair_theme(chart: alt.Chart) -> alt.Chart:
    """Apply the shared Mission Control chart chrome."""
    return chart.configure(
        background="transparent",
        font="IBM Plex Sans",
        view=alt.ViewConfig(strokeWidth=0),
        axis=alt.AxisConfig(
            labelColor=_TEXT_MUTED,
            titleColor=_TEXT_MUTED,
            gridColor="rgba(49,64,75,0.35)",
            domainColor="rgba(49,64,75,0.65)",
            tickColor="rgba(49,64,75,0.65)",
            labelFontSize=10,
            titleFontSize=10,
        ),
        legend=alt.LegendConfig(
            labelColor=_TEXT_MUTED,
            titleColor=_TEXT_MUTED,
            labelFontSize=10,
            titleFontSize=10,
        ),
    )


def inject_cyber_lab_css() -> None:
    """Injects scoped CSS for the Mission Control investigation panels."""
    mono = "'IBM Plex Mono','Cascadia Code',Consolas,monospace"
    st.markdown(
        f"""
        <style>
        .ms-id-card, .ms-pipeline, .ms-verdict-hero, .ms-thumb-meta {{
            background: {_BG_CARD};
            border: 1px solid {_BORDER};
            border-radius: 2px;
            color: {_TEXT_PRIMARY};
        }}
        .ms-id-card {{ padding: 12px 14px; margin-bottom: 10px; }}
        .ms-id-card.baseline {{ border-left: 3px solid {_ACCENT_CYAN}; }}
        .ms-id-card.candidate {{ border-left: 3px solid {_WARN_AMBER}; }}
        .ms-badge {{
            display: inline-block;
            font-family: {mono};
            font-size: 7.5px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 1px 6px;
            border-radius: 2px;
            margin-bottom: 6px;
        }}
        .ms-badge-base {{ background: rgba(92,200,215,0.10); color: {_ACCENT_CYAN}; border: 1px solid rgba(92,200,215,0.35); }}
        .ms-badge-cand {{ background: rgba(232,163,61,0.10); color: {_WARN_AMBER}; border: 1px solid rgba(232,163,61,0.35); }}
        .ms-id-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 5px 14px;
            margin-top: 8px;
            font-size: 10.5px;
        }}
        .ms-id-label {{
            color: {_TEXT_MUTED}; font-family: {mono}; font-size: 7.5px;
            text-transform: uppercase; letter-spacing: 0.08em;
        }}
        .ms-id-val {{
            color: {_TEXT_PRIMARY}; font-family: {mono}; font-size: 9.5px;
            font-weight: 500; word-break: break-word;
        }}
        .ms-pipeline {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            padding: 10px 12px;
            margin: 10px 0 14px 0;
            overflow-x: auto;
        }}
        .ms-step {{
            flex: 1;
            min-width: 118px;
            background: {_BG_SUB};
            border: 1px solid {_BORDER};
            border-radius: 2px;
            padding: 7px 9px;
            text-align: center;
            font-family: {mono};
            font-size: 8.5px;
            color: {_TEXT_MUTED};
        }}
        .ms-step.done {{ border-color: rgba(70,196,111,0.50); color: {_PASS_GREEN}; background: rgba(70,196,111,0.08); }}
        .ms-step.active {{ border-color: {_ACCENT_CYAN}; color: {_ACCENT_CYAN}; background: rgba(92,200,215,0.08); }}
        .ms-step.warn {{ border-color: {_WARN_AMBER}; color: {_WARN_AMBER}; background: rgba(232,163,61,0.08); }}
        .ms-step.fail {{ border-color: {_FAIL_RED}; color: {_FAIL_RED}; background: rgba(255,92,92,0.08); }}
        .ms-arrow {{ color: {_TEXT_MUTED}; font-family: {mono}; font-size: 10px; }}
        .ms-verdict-hero {{ padding: 14px 18px; margin: 10px 0 14px 0; }}
        .ms-verdict-hero.PASS {{ border-left: 3px solid {_PASS_GREEN}; background: linear-gradient(90deg, rgba(70,196,111,0.10), {_BG_CARD} 42%); }}
        .ms-verdict-hero.WARN {{ border-left: 3px solid {_WARN_AMBER}; background: linear-gradient(90deg, rgba(232,163,61,0.10), {_BG_CARD} 42%); }}
        .ms-verdict-hero.FAIL {{ border-left: 3px solid {_FAIL_RED}; background: linear-gradient(90deg, rgba(255,92,92,0.10), {_BG_CARD} 42%); }}
        .ms-tag-pill {{
            display: inline-block;
            padding: 2px 7px;
            margin: 2px 3px 2px 0;
            border-radius: 2px;
            font-family: {mono};
            font-size: 8px;
            font-weight: 500;
        }}
        .ms-tag-shared {{ background: rgba(92,200,215,0.10); color: {_ACCENT_CYAN}; border: 1px solid rgba(92,200,215,0.35); }}
        .ms-tag-lost {{ background: rgba(255,92,92,0.10); color: #ff8b8b; border: 1px solid rgba(255,92,92,0.35); }}
        .ms-tag-new {{ background: rgba(232,163,61,0.10); color: {_WARN_AMBER}; border: 1px solid rgba(232,163,61,0.35); }}
        .ms-tag-neutral {{ background: rgba(131,148,161,0.10); color: {_TEXT_PRIMARY}; border: 1px solid rgba(131,148,161,0.28); }}
        .ms-thumb-meta {{
            padding: 7px 9px;
            margin-top: 4px;
            margin-bottom: 6px;
            font-size: 9px;
            color: {_TEXT_PRIMARY};
        }}
        .ms-status-pill {{
            display: inline-block;
            font-family: {mono};
            font-size: 7px;
            font-weight: 600;
            padding: 1px 6px;
            border-radius: 2px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .ms-status-OK {{ background: rgba(70,196,111,0.10); color: {_PASS_GREEN}; border: 1px solid rgba(70,196,111,0.35); }}
        .ms-status-WARN {{ background: rgba(232,163,61,0.10); color: {_WARN_AMBER}; border: 1px solid rgba(232,163,61,0.35); }}
        .ms-status-FAIL {{ background: rgba(255,92,92,0.10); color: #ff8b8b; border: 1px solid rgba(255,92,92,0.35); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_params(total_params: Any) -> str:
    if isinstance(total_params, (int, float)) and total_params > 0:
        if total_params >= 1_000_000:
            return f"{total_params / 1_000_000:.1f}M ({int(total_params):,})"
        return f"{int(total_params):,}"
    return "Unavailable"


def render_model_identity_panels(
    base_meta: Dict[str, Any],
    cand_meta: Dict[str, Any],
) -> None:
    """Renders side-by-side Model Identity Panels for Baseline and Candidate."""
    col_b, col_c = st.columns(2)
    for col, role, meta in [
        (col_b, "baseline", base_meta),
        (col_c, "candidate", cand_meta),
    ]:
        extra = meta.get("extra", {}) if isinstance(meta.get("extra"), dict) else {}
        model_name = html.escape(str(meta.get("model_name", "Unknown")))
        arch_raw = str(meta.get("architecture") or extra.get("architecture_display") or "Unknown")
        if arch_raw == "ram_swin_large":
            arch_disp = "RAM (ram)"
        elif arch_raw == "ram_plus_swin_large":
            arch_disp = "RAM++ (ram_plus)"
        else:
            arch_disp = str(extra.get("architecture_display") or arch_raw)
        backbone = html.escape(str(extra.get("backbone") or "Swin-Large"))
        ckpt = html.escape(str(extra.get("checkpoint_name") or "In-memory / Snapshot"))
        dev = html.escape(str(extra.get("device") or "auto"))
        params = html.escape(_format_params(extra.get("total_parameters")))
        badge_cls = "ms-badge-base" if role == "baseline" else "ms-badge-cand"
        role_label = "BASELINE MODEL" if role == "baseline" else "CANDIDATE MODEL"

        with col:
            st.markdown(
                f"""
                <div class="ms-id-card {role}">
                    <span class="ms-badge {badge_cls}">{role_label}</span>
                    <div style="font-size:1.05rem;font-weight:700;margin-bottom:2px;">{model_name}</div>
                    <div class="ms-id-grid">
                        <div><div class="ms-id-label">Architecture</div><div class="ms-id-val">{html.escape(arch_disp)}</div></div>
                        <div><div class="ms-id-label">Backbone</div><div class="ms-id-val">{backbone}</div></div>
                        <div><div class="ms-id-label">Checkpoint</div><div class="ms-id-val">{ckpt}</div></div>
                        <div><div class="ms-id-label">Device</div><div class="ms-id-val">{dev}</div></div>
                        <div><div class="ms-id-label">Parameters</div><div class="ms-id-val">{params}</div></div>
                        <div><div class="ms-id-label">Vocabulary</div><div class="ms-id-val">{meta.get('num_tags', 4585)} tags</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_execution_pipeline(
    gate_result: Optional[RegressionGateResult] = None,
    has_baseline: bool = False,
    has_candidate: bool = False,
    is_running: bool = False,
    active_stage: int = 0,
) -> None:
    """
    Renders the horizontal execution pipeline:
    Input Dataset → Baseline Model → Candidate Model → Perturbation Evaluation → Regression Analysis → Verdict
    """
    stages = [
        ("1. Input Dataset", "Benchmark / Upload"),
        ("2. Baseline Model", "Reference Inference"),
        ("3. Candidate Model", "Target Inference"),
        ("4. Perturbation Eval", "L∞ Perturbations"),
        ("5. Regression Analysis", "Delta & Trust Audit"),
        ("6. Gate Verdict", gate_result.verdict.value if gate_result else "Pending"),
    ]

    html_parts = ['<div class="ms-pipeline">']
    for idx, (title, sub) in enumerate(stages):
        cls = "ms-step"
        icon = "○"
        if gate_result is not None:
            if idx < 5:
                cls += " done"
                icon = "✓"
            else:
                v = gate_result.verdict
                cls += " done" if v == GateVerdict.PASS else (" warn" if v == GateVerdict.WARN else " fail")
                icon = "✅" if v == GateVerdict.PASS else ("⚠️" if v == GateVerdict.WARN else "❌")
        elif is_running:
            if idx < active_stage:
                cls += " done"
                icon = "✓"
            elif idx == active_stage:
                cls += " active"
                icon = "⟳"
        else:
            if idx == 0 or (idx == 1 and has_baseline) or (idx == 2 and has_candidate):
                cls += " done"
                icon = "✓"

        html_parts.append(
            f'<div class="{cls}"><div style="font-weight:700;">{icon} {html.escape(title)}</div>'
            f'<div style="font-size:0.70rem;opacity:0.85;">{html.escape(sub)}</div></div>'
        )
        if idx < len(stages) - 1:
            html_parts.append('<div class="ms-arrow">→</div>')
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_security_verdict_panel(res: RegressionGateResult) -> None:
    """Renders the prominent PASS/WARN/FAIL Security Verdict Panel."""
    v = res.verdict.value
    icon = "✅" if res.verdict == GateVerdict.PASS else ("⚠️" if res.verdict == GateVerdict.WARN else "❌")
    n_samples = res.baseline_metadata.get("num_samples", 0)

    # Identify main regression detected (largest negative impact FAIL or WARN metric)
    main_reg = "None detected"
    worst_deltas = [
        d for d in res.metric_deltas.values() if d.status in (MetricStatus.FAIL, MetricStatus.WARN)
    ]
    if worst_deltas:
        worst = sorted(worst_deltas, key=lambda x: (0 if x.status == MetricStatus.FAIL else 1, -abs(x.delta)))[0]
        sign = "+" if worst.delta > 0 else ""
        main_reg = f"{worst.metric_name} ({sign}{worst.delta:.2f})"
    elif res.failures:
        main_reg = res.failures[0][:90]

    st.markdown(
        f"""
        <div class="ms-verdict-hero {v}">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                <div>
                    <div style="font-size:0.76rem;letter-spacing:0.08em;text-transform:uppercase;color:{_TEXT_MUTED};">
                        SECURITY REGRESSION GATE VERDICT
                    </div>
                    <div style="font-size:1.6rem;font-weight:800;margin-top:2px;">{icon} {v}</div>
                </div>
                <div style="font-size:0.88rem;color:{_TEXT_PRIMARY};max-width:620px;">
                    {html.escape(res.summary)}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Critical Failures", str(len(res.failures)))
    c2.metric("Warnings", str(len(res.warnings)))
    c3.metric("Passed Checks", str(len(res.passed_checks)))
    c4.metric("Benchmark Size", f"{n_samples} images")
    c5.metric("Main Regression", main_reg if len(main_reg) <= 26 else main_reg[:24] + "…", help=main_reg)


def render_comparative_analytics(
    res: RegressionGateResult,
    base_snap: EvaluationSnapshot,
    cand_snap: EvaluationSnapshot,
) -> None:
    """Renders interactive Altair comparative analytics charts."""
    if not res.metric_deltas:
        return

    st.subheader("📊 Comparative Security Analytics")

    rate_keys = [
        "mean_jaccard_similarity",
        "mean_tag_retention_rate",
        "tag_agreement_rate",
        "semantic_consistency",
    ]
    rate_rows = []
    for k in rate_keys:
        if k in res.metric_deltas:
            d = res.metric_deltas[k]
            label = k.replace("_", " ").title()
            rate_rows.append({"Metric": label, "Model": "Baseline", "Value (%)": d.baseline_value})
            rate_rows.append({"Metric": label, "Model": "Candidate", "Value (%)": d.candidate_value})

    delta_rows = []
    for k, d in res.metric_deltas.items():
        delta_rows.append({
            "Metric": k,
            "Delta": round(d.delta, 2),
            "Status": d.status.value,
            "Direction": "Higher is better" if d.direction.value == "HIGHER_IS_BETTER" else "Lower is better",
        })

    col_l, col_r = st.columns(2)
    with col_l:
        if rate_rows:
            st.markdown("**Clean vs Perturbed Tag Stability (%)**")
            df_rates = pd.DataFrame(rate_rows)
            chart_rates = (
                alt.Chart(df_rates)
                .mark_bar(cornerRadius=0)
                .encode(
                    x=alt.X("Metric:N", axis=alt.Axis(labelAngle=-20, title=None)),
                    y=alt.Y("Value (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(domain=["Baseline", "Candidate"], range=[_ACCENT_CYAN, _WARN_AMBER]),
                    ),
                    xOffset="Model:N",
                    tooltip=["Metric", "Model", alt.Tooltip("Value (%):Q", format=".2f")],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(_altair_theme(chart_rates), use_container_width=True, theme=None)

    with col_r:
        if delta_rows:
            st.markdown("**Metric Delta (Candidate − Baseline)**")
            df_delta = pd.DataFrame(delta_rows)
            chart_delta = (
                alt.Chart(df_delta)
                .mark_bar(cornerRadius=0)
                .encode(
                    y=alt.Y("Metric:N", sort=None, title=None),
                    x=alt.X("Delta:Q", title="Delta (Candidate − Baseline)"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["OK", "WARN", "FAIL"],
                            range=[_PASS_GREEN, _WARN_AMBER, _FAIL_RED],
                        ),
                    ),
                    tooltip=["Metric", alt.Tooltip("Delta:Q", format="+.2f"), "Status", "Direction"],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(_altair_theme(chart_delta), use_container_width=True, theme=None)

    # Latency & Tag Count Comparison
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        b_lat = base_snap.metrics.get("mean_latency_ms")
        c_lat = cand_snap.metrics.get("mean_latency_ms")
        df_lat = pd.DataFrame([
            {"Model": "Baseline", "Mean Latency (ms)": b_lat},
            {"Model": "Candidate", "Mean Latency (ms)": c_lat},
        ])
        st.markdown("**Inference Latency Comparison (Lower is Better)**")
        chart_lat = (
            alt.Chart(df_lat)
            .mark_bar(cornerRadius=0, size=42)
            .encode(
                x=alt.X("Model:N", title=None),
                y=alt.Y("Mean Latency (ms):Q"),
                color=alt.Color("Model:N", scale=alt.Scale(domain=["Baseline", "Candidate"], range=[_ACCENT_CYAN, _WARN_AMBER]), legend=None),
                tooltip=["Model", alt.Tooltip("Mean Latency (ms):Q", format=".2f")],
            )
            .properties(height=220)
        )
        st.altair_chart(_altair_theme(chart_lat), use_container_width=True, theme=None)
        if b_lat is None or c_lat is None:
            st.caption("Missing latency measurements are omitted, not treated as zero.")

    with col_b2:
        tag_metrics = [
            ("Avg Clean Tags", "avg_tags_detected"),
            ("Tags Lost / Img", "tags_lost_per_image"),
            ("New Tags / Img", "new_tags_per_image"),
        ]
        tag_rows = []
        for label, key in tag_metrics:
            if key in base_snap.metrics or key in cand_snap.metrics:
                for name, snapshot in (("Baseline", base_snap), ("Candidate", cand_snap)):
                    value = snapshot.metrics.get(key)
                    if value is not None:
                        tag_rows.append({"Metric": label, "Model": name, "Tags": value})
        if tag_rows:
            st.markdown("**Tag Volume & Perturbation Churn**")
            df_tags = pd.DataFrame(tag_rows)
            chart_tags = (
                alt.Chart(df_tags)
                .mark_bar(cornerRadius=0)
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Tags:Q"),
                    color=alt.Color("Model:N", scale=alt.Scale(domain=["Baseline", "Candidate"], range=[_ACCENT_CYAN, _WARN_AMBER])),
                    xOffset="Model:N",
                    tooltip=["Metric", "Model", alt.Tooltip("Tags:Q", format=".2f")],
                )
                .properties(height=220)
            )
            st.altair_chart(_altair_theme(chart_tags), use_container_width=True, theme=None)


def _render_tag_pills(tags: List[str], pill_cls: str) -> str:
    if not tags:
        return f'<span style="color:{_TEXT_MUTED};font-size:0.82rem;">(none)</span>'
    return "".join(f'<span class="ms-tag-pill {pill_cls}">{html.escape(t)}</span>' for t in tags)


def compute_forensic_gallery_summary(forensic_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Computes dataset-level summary statistics and per-image gallery rows from
    live RAM/RAM++ forensic records. Pure helper for deterministic UI and testing.
    """
    if not forensic_data:
        return None
    images: List[Tuple[str, Image.Image]] = forensic_data.get("images") or []
    base_records: List[Dict[str, Any]] = forensic_data.get("baseline_per_image") or []
    cand_records: List[Dict[str, Any]] = forensic_data.get("candidate_per_image") or []

    if not images or not cand_records:
        return None

    rows: List[Dict[str, Any]] = []
    n_total = min(len(images), len(cand_records))

    for idx in range(n_total):
        img_name, _ = images[idx]
        c_rec = cand_records[idx]
        b_rec = base_records[idx] if idx < len(base_records) else {}

        c_clean = c_rec.get("clean_tags", [])
        b_clean = b_rec.get("clean_tags", []) if b_rec else []
        c_set = set(c_clean)
        b_set = set(b_clean)

        shared_vs_base = sorted(b_set & c_set) if b_rec else sorted(c_set)
        lost_vs_base = sorted(b_set - c_set) if b_rec else []
        new_vs_base = sorted(c_set - b_set) if b_rec else []

        adv_lost = c_rec.get("lost_tags") or []
        adv_new = c_rec.get("new_tags") or []
        retention = c_rec.get("retention")
        jaccard = c_rec.get("jaccard")

        measured = bool(c_rec.get("perturbation_evaluated", c_rec.get(
            "adversarial_evaluated", forensic_data.get("perturbation_evaluated", forensic_data.get("evaluate_adversarial", False))
        )))
        effective_lost = len(lost_vs_base) if b_rec else (len(adv_lost) if measured else None)
        effective_new = len(new_vs_base) if b_rec else (len(adv_new) if measured else None)

        if (retention is not None and retention < 60.0) or (jaccard is not None and jaccard < 50.0) or (b_rec and len(b_set) > 0 and len(lost_vs_base) >= max(2, len(b_set) // 2)):
            status = "FAIL"
        elif (retention is not None and retention < 90.0) or (jaccard is not None and jaccard < 85.0) or (effective_lost is not None and effective_lost > 0):
            status = "WARN"
        elif retention is None or jaccard is None:
            status = "NOT_RUN"
        else:
            status = "OK"

        rows.append({
            "idx": idx,
            "image_name": img_name,
            "status": status,
            "retention": round(retention, 2) if retention is not None else None,
            "jaccard": round(jaccard, 2) if jaccard is not None else None,
            "adv_lost_count": len(adv_lost),
            "adv_new_count": len(adv_new),
            "lost_vs_base_count": len(lost_vs_base),
            "new_vs_base_count": len(new_vs_base),
            "display_lost_count": effective_lost,
            "display_new_count": effective_new,
            "clean_tags": c_clean,
            "adv_tags": c_rec.get("adv_tags") or [],
            "overlap_tags": c_rec.get("overlap_tags") or [],
            "adv_lost_tags": adv_lost,
            "adv_new_tags": adv_new,
            "base_clean_tags": b_clean,
            "shared_vs_base": shared_vs_base,
            "lost_vs_base": lost_vs_base,
            "new_vs_base": new_vs_base,
            "perturbation_evaluated": measured,
            "perturbation_linf": c_rec.get("perturbation_linf"),
            "perturbation_l2": c_rec.get("perturbation_l2"),
            "perturbation_mean_abs": c_rec.get("perturbation_mean_abs"),
        })

    if not rows:
        return None

    images_with_regressions = sum(1 for r in rows if r["status"] in ("WARN", "FAIL"))
    retention_values = [r["retention"] for r in rows if r["retention"] is not None]
    jaccard_values = [r["jaccard"] for r in rows if r["jaccard"] is not None]
    avg_retention = round(sum(retention_values) / len(retention_values), 2) if retention_values else None
    avg_jaccard = round(sum(jaccard_values) / len(jaccard_values), 2) if jaccard_values else None
    lost_values = [r["display_lost_count"] for r in rows if r["display_lost_count"] is not None]
    new_values = [r["display_new_count"] for r in rows if r["display_new_count"] is not None]
    avg_lost = round(sum(lost_values) / len(lost_values), 2) if lost_values else None
    avg_new = round(sum(new_values) / len(new_values), 2) if new_values else None

    return {
        "total_images": len(rows),
        "images_with_regressions": images_with_regressions,
        "avg_retention": avg_retention,
        "avg_jaccard": avg_jaccard,
        "avg_lost_tags": avg_lost,
        "avg_new_tags": avg_new,
        "has_baseline_comparison": bool(base_records),
        "rows": rows,
    }


def render_tag_impact_and_forensics(forensic_data: Optional[Dict[str, Any]]) -> None:
    """
    Renders the compact Multi-Image Forensic Report:
      - Dataset-level summary metrics
      - Aggregate perturbation and tag-churn visualizations
      - 4-column responsive thumbnail evidence gallery
      - Click-to-expand single-image forensic detail panel (avoids stacking full-size images)
    """
    summary = compute_forensic_gallery_summary(forensic_data)
    if not summary or not forensic_data:
        return

    images: List[Tuple[str, Image.Image]] = forensic_data.get("images") or []
    epsilon: float = float(forensic_data.get("epsilon", 8.0 / 255.0))
    rows: List[Dict[str, Any]] = summary["rows"]

    st.subheader("🔬 Multi-Image Forensic Report & Tag Impact Explorer")
    st.caption(
        "Compact dataset-wide forensic overview and responsive thumbnail gallery. "
        "Click **Inspect** on any thumbnail to expand its detailed tag comparison. "
        "(`inference_ram` returns discrete tag sets without confidence scores, so scores are not fabricated.)"
    )
    if forensic_data.get("perturbation_method") == "seeded_random_sign_noise_v1":
        st.caption("Perturbations are seeded random sign noise, not adversarial attacks; these are noise-stability results.")

    # ── B. Dataset-Level Summary ─────────────────────────────────────────────
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Images Evaluated", str(summary["total_images"]))
    s2.metric("With Regressions", str(summary["images_with_regressions"]))
    s3.metric("Avg Tag Retention", f"{summary['avg_retention']:.1f}%" if summary["avg_retention"] is not None else "Unavailable")
    s4.metric("Avg Jaccard Sim.", f"{summary['avg_jaccard']:.1f}%" if summary["avg_jaccard"] is not None else "Unavailable")
    s5.metric("Avg Lost Tags / Img", f"{summary['avg_lost_tags']:.2f}" if summary["avg_lost_tags"] is not None else "Unavailable")
    s6.metric("Avg New Tags / Img", f"{summary['avg_new_tags']:.2f}" if summary["avg_new_tags"] is not None else "Unavailable")

    # ── C. Aggregate Perturbation Visualization ──────────────────────────────
    with st.expander("📊 Aggregate Tag Stability & Churn Charts", expanded=True):
        agg_c1, agg_c2 = st.columns(2)
        with agg_c1:
            rob_rows = []
            for r in rows:
                if r["retention"] is not None:
                    rob_rows.append({"Image": r["image_name"], "Metric": "Retention (%)", "Value": r["retention"]})
                if r["jaccard"] is not None:
                    rob_rows.append({"Image": r["image_name"], "Metric": "Jaccard (%)", "Value": r["jaccard"]})
            df_rob = pd.DataFrame(rob_rows, columns=["Image", "Metric", "Value"])
            chart_rob = (
                alt.Chart(df_rob)
                .mark_bar(cornerRadius=0)
                .encode(
                    x=alt.X("Image:N", sort=None, axis=alt.Axis(labelAngle=-25, title=None)),
                    y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 100]), title="Score (%)"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(domain=["Retention (%)", "Jaccard (%)"], range=[_ACCENT_CYAN, _WARN_AMBER]),
                    ),
                    xOffset="Metric:N",
                    tooltip=["Image", "Metric", alt.Tooltip("Value:Q", format=".1f")],
                )
                .properties(height=220, title="Per-Image Tag Stability")
            )
            if rob_rows:
                st.altair_chart(_altair_theme(chart_rob), use_container_width=True, theme=None)
            else:
                st.info("Tag stability measurements are unavailable.")

        with agg_c2:
            churn_rows = []
            for r in rows:
                if r["display_lost_count"] is not None:
                    churn_rows.append({"Image": r["image_name"], "Type": "Lost Tags", "Count": r["display_lost_count"]})
                if r["display_new_count"] is not None:
                    churn_rows.append({"Image": r["image_name"], "Type": "New Tags", "Count": r["display_new_count"]})
            df_churn = pd.DataFrame(churn_rows, columns=["Image", "Type", "Count"])
            chart_churn = (
                alt.Chart(df_churn)
                .mark_bar(cornerRadius=0)
                .encode(
                    x=alt.X("Image:N", sort=None, axis=alt.Axis(labelAngle=-25, title=None)),
                    y=alt.Y("Count:Q", title="Tag Count"),
                    color=alt.Color(
                        "Type:N",
                        scale=alt.Scale(domain=["Lost Tags", "New Tags"], range=[_FAIL_RED, _WARN_AMBER]),
                    ),
                    xOffset="Type:N",
                    tooltip=["Image", "Type", "Count"],
                )
                .properties(height=220, title="Lost vs. New Tags per Image")
            )
            if churn_rows:
                st.altair_chart(_altair_theme(chart_churn), use_container_width=True, theme=None)
            else:
                st.info("Tag churn measurements are unavailable.")

        # Real tensor perturbation intensity chart (only when actual stats exist)
        pert_rows = [
            {
                "Image": r["image_name"],
                "L∞ Norm": r["perturbation_linf"],
                "Mean |Δ|": r["perturbation_mean_abs"],
            }
            for r in rows
            if r.get("perturbation_evaluated") and r.get("perturbation_linf") is not None
        ]
        if pert_rows:
            df_pert = pd.DataFrame(pert_rows)
            chart_pert = (
                alt.Chart(df_pert)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=_ACCENT_CYAN)
                .encode(
                    x=alt.X("Image:N", sort=None, axis=alt.Axis(labelAngle=-25, title=None)),
                    y=alt.Y("L∞ Norm:Q", title="Actual L∞ Perturbation"),
                    tooltip=["Image", alt.Tooltip("L∞ Norm:Q", format=".6f"), alt.Tooltip("Mean |Δ|:Q", format=".6f")],
                )
                .properties(height=160, title=f"Actual Tensor Perturbation Intensity (Budget ε = {epsilon:.6f})")
            )
            st.altair_chart(_altair_theme(chart_pert), use_container_width=True, theme=None)

    # ── A. Multi-Image Evidence Gallery (4 columns on wide screens) ──────────
    st.markdown("#### 🖼️ Multi-Image Evidence Gallery")
    if "ram_forensic_selected_idx" not in st.session_state or st.session_state["ram_forensic_selected_idx"] >= len(rows):
        st.session_state["ram_forensic_selected_idx"] = 0

    for row_start in range(0, len(rows), 4):
        cols = st.columns(4)
        for col_offset in range(4):
            idx = row_start + col_offset
            if idx >= len(rows):
                break
            r = rows[idx]
            img_name, pil_img = images[idx]
            thumb = pil_img.convert("RGB").copy()
            thumb.thumbnail((160, 160))

            with cols[col_offset]:
                st.image(thumb, use_container_width=True)
                st.markdown(
                    f"""
                    <div class="ms-thumb-meta">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
                            <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="{html.escape(img_name)}">{html.escape(img_name)}</strong>
                            <span class="ms-status-pill ms-status-{r['status']}">{r['status']}</span>
                        </div>
                        <div style="color:{_TEXT_MUTED};margin-top:3px;">
                            Retention: <strong>{f"{r['retention']:.0f}%" if r['retention'] is not None else "Unavailable"}</strong> · Lost: <strong>{r['display_lost_count'] if r['display_lost_count'] is not None else "Unavailable"}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("🔍 Inspect", key=f"ram_gallery_btn_{idx}", use_container_width=True):
                    st.session_state["ram_forensic_selected_idx"] = idx

    # ── Click-to-Expand Single-Image Forensic Detail Panel ───────────────────
    sel_idx = int(st.session_state.get("ram_forensic_selected_idx", 0))
    sel_row = rows[sel_idx]
    sel_name, sel_pil = images[sel_idx]

    with st.expander(f"🔎 Expanded Forensic Inspection — {sel_name} ({sel_row['status']})", expanded=True):
        det_c1, det_c2 = st.columns([1, 2])
        with det_c1:
            rgb_384 = sel_pil.convert("RGB").resize((384, 384))
            st.image(rgb_384, caption=f"Original: {sel_name}", use_container_width=True)
            if sel_row["perturbation_evaluated"] and sel_row.get("perturbation_linf") is not None:
                st.caption(
                    f"Actual Tensor Perturbation — L∞: `{sel_row['perturbation_linf']:.6f}` · "
                    f"L2: `{sel_row['perturbation_l2']:.4f}` · "
                    f"Mean |Δ|: `{sel_row['perturbation_mean_abs']:.6f}`"
                )

        with det_c2:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tag Retention", f"{sel_row['retention']:.1f}%" if sel_row["retention"] is not None else "Unavailable")
            m2.metric("Jaccard Sim.", f"{sel_row['jaccard']:.1f}%" if sel_row["jaccard"] is not None else "Unavailable")
            m3.metric("Lost Tags", str(sel_row["display_lost_count"]) if sel_row["display_lost_count"] is not None else "Unavailable")
            m4.metric("New Tags", str(sel_row["display_new_count"]) if sel_row["display_new_count"] is not None else "Unavailable")

            if summary["has_baseline_comparison"]:
                st.markdown("**Baseline vs. Candidate Clean Tags**")
                bc1, bc2 = st.columns(2)
                with bc1:
                    st.caption(f"Baseline Tags ({len(sel_row['base_clean_tags'])})")
                    st.markdown(_render_tag_pills(sel_row["base_clean_tags"], "ms-tag-neutral"), unsafe_allow_html=True)
                with bc2:
                    st.caption(f"Candidate Tags ({len(sel_row['clean_tags'])})")
                    st.markdown(_render_tag_pills(sel_row["clean_tags"], "ms-tag-neutral"), unsafe_allow_html=True)

                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    st.caption(f"Shared ({len(sel_row['shared_vs_base'])})")
                    st.markdown(_render_tag_pills(sel_row["shared_vs_base"], "ms-tag-shared"), unsafe_allow_html=True)
                with sc2:
                    st.caption(f"Lost vs Baseline ({len(sel_row['lost_vs_base'])})")
                    st.markdown(_render_tag_pills(sel_row["lost_vs_base"], "ms-tag-lost"), unsafe_allow_html=True)
                with sc3:
                    st.caption(f"New vs Baseline ({len(sel_row['new_vs_base'])})")
                    st.markdown(_render_tag_pills(sel_row["new_vs_base"], "ms-tag-new"), unsafe_allow_html=True)

            if sel_row["perturbation_evaluated"]:
                st.markdown("**Perturbation Comparison (Clean ↔ Perturbed)**")
                ac1, ac2 = st.columns(2)
                with ac1:
                    st.caption(f"Perturbed Predictions ({len(sel_row['adv_tags'])})")
                    st.markdown(_render_tag_pills(sel_row["adv_tags"], "ms-tag-neutral"), unsafe_allow_html=True)
                with ac2:
                    st.caption(f"Lost ({len(sel_row['adv_lost_tags'])}) / New ({len(sel_row['adv_new_tags'])})")
                    st.markdown(
                        _render_tag_pills(sel_row["adv_lost_tags"], "ms-tag-lost")
                        + _render_tag_pills(sel_row["adv_new_tags"], "ms-tag-new"),
                        unsafe_allow_html=True,
                    )
