"""
Streamlit Workspace Renderer for the ModelShield Semantic Security Firewall.

Matches the ModelShield dark mission-control design language:
  - Canvas: #080b0e | Primary panels: #0e1419 | Secondary panels: #121a21
  - Borders: #222e37 | Primary text: #e7eef3 | Muted text: #8394a1
  - Typography: IBM Plex Sans + IBM Plex Mono
  - Semantics: #46c46f (ALLOW/PASS), #e8a33d (HOLD/ACTIVE/WARN),
    #ff5c5c (BLOCK/ERROR), #5cc8d7 (INFO/INFERENCE)
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from blue_team.semantic_firewall.batch import (
    DEFAULT_MAX_BATCH_IMAGES,
    ZipSecurityError,
    inspect_zip_archive,
)
from blue_team.semantic_firewall.engine import (
    SemanticSecurityFirewall,
    compute_outcome_counts,
    get_latest_request_events,
)
from blue_team.semantic_firewall.image_validation import validate_image_input
from blue_team.semantic_firewall.schemas import (
    BatchSummary,
    FinalOutcome,
    FirewallResult,
    RequestDecision,
    RuleDecision,
    SecurityEvent,
)
from blue_team.semantic_firewall.storage import StoragePersistenceError
from blue_team.semantic_firewall.time_utils import (
    format_local_timestamp,
    get_local_timezone_label,
)
from ui import workspace_kit as kit


def _inject_firewall_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        .fw-root {
            font-family: 'IBM Plex Sans', sans-serif;
            color: #e7eef3;
            background: #080b0e;
        }
        .fw-topbar {
            background: #0e1419;
            border: 1px solid #222e37;
            border-top: 2px solid #e8a33d;
            padding: 12px 16px;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }
        .fw-kicker {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #e8a33d;
            margin-bottom: 3px;
        }
        .fw-title {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #e7eef3;
        }
        .fw-desc {
            font-size: 0.9rem;
            color: #8394a1;
            margin-top: 2px;
            line-height: 1.55;
        }
        .fw-pipeline {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            background: #0e1419;
            border: 1px solid #222e37;
            padding: 9px 12px;
            margin-bottom: 10px;
            overflow-x: auto;
        }
        .fw-stage {
            flex: 1;
            min-width: 122px;
            background: #121a21;
            border: 1px solid #222e37;
            padding: 6px 8px;
            text-align: center;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #8394a1;
        }
        .fw-stage-done { border-color: rgba(70, 196, 111, 0.55); color: #e7eef3; background: rgba(70, 196, 111, 0.07); }
        .fw-stage-active { border-color: #e8a33d; color: #e8a33d; background: rgba(232, 163, 61, 0.08); }
        .fw-stage-err { border-color: rgba(255, 92, 92, 0.6); color: #ff5c5c; background: rgba(255, 92, 92, 0.08); }
        .fw-arrow {
            color: #8394a1;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.85rem;
        }
        .fw-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
            gap: 8px;
            margin-bottom: 12px;
        }
        .fw-metric {
            background: #0e1419;
            border: 1px solid #222e37;
            padding: 10px 12px;
        }
        .fw-metric-label {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.76rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #8394a1;
        }
        .fw-metric-val {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.5rem;
            font-weight: 600;
            color: #e7eef3;
            margin-top: 2px;
        }
        .fw-sec-label {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #8394a1;
            margin-bottom: 6px;
        }
        .fw-panel {
            background: #0e1419;
            border: 1px solid #222e37;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .fw-panel-sub {
            background: #121a21;
            border: 1px solid #222e37;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
        .fw-group-allow { border-top: 2px solid #46c46f; }
        .fw-group-hold { border-top: 2px solid #e8a33d; }
        .fw-group-block { border-top: 2px solid #ff5c5c; }
        .fw-group-info { border-top: 2px solid #5cc8d7; }
        .fw-banner {
            background: #0e1419;
            border: 1px solid #222e37;
            padding: 12px 16px;
            margin: 8px 0 10px 0;
        }
        .fw-banner-ALLOW, .fw-banner-ALLOWED { border-left: 4px solid #46c46f; }
        .fw-banner-PARTIALLY_ALLOWED { border-left: 4px solid #5cc8d7; }
        .fw-banner-REVIEW_REQUIRED, .fw-banner-HELD { border-left: 4px solid #e8a33d; }
        .fw-banner-BLOCK, .fw-banner-BLOCKED { border-left: 4px solid #ff5c5c; }
        .fw-banner-ERROR { border-left: 4px solid #ff5c5c; }
        .fw-pill {
            display: inline-block;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.82rem;
            padding: 2px 8px;
            margin: 2px 4px 2px 0;
            border: 1px solid #222e37;
            background: #121a21;
            color: #e7eef3;
        }
        .fw-pill-allow { border-color: rgba(70, 196, 111, 0.5); color: #46c46f; background: rgba(70, 196, 111, 0.08); }
        .fw-pill-hold { border-color: rgba(232, 163, 61, 0.5); color: #e8a33d; background: rgba(232, 163, 61, 0.08); }
        .fw-pill-block { border-color: rgba(255, 92, 92, 0.5); color: #ff5c5c; background: rgba(255, 92, 92, 0.08); }
        .fw-pill-info { border-color: rgba(92, 200, 215, 0.5); color: #5cc8d7; background: rgba(92, 200, 215, 0.08); }
        .fw-precedence {
            display: flex;
            align-items: center;
            gap: 8px;
            background: #121a21;
            border: 1px solid #222e37;
            padding: 8px 12px;
            margin: 8px 0 12px 0;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.82rem;
            flex-wrap: wrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_pills(tags: List[str], css_cls: str) -> str:
    if not tags:
        return '<span style="color:#8394a1;font-family:\'IBM Plex Mono\',monospace;font-size:0.76rem;">(none)</span>'
    return "".join(f'<span class="fw-pill {css_cls}">{html.escape(t)}</span>' for t in tags)


def _run_real_ram_inference(rgb_image: Image.Image) -> Tuple[str, str]:
    """
    Runs the existing cached RAM++ model and official inference_ram() pipeline.
    Returns discrete (tags_en, tags_cn) strings without fabricated scores.
    """
    from model.ram_loader import load_ram_model
    from ram import inference

    model, preprocess, device = load_ram_model()
    tensor = preprocess(rgb_image).unsqueeze(0).to(device)
    with torch.no_grad():
        tags_en, tags_cn = inference.inference_ram(tensor, model)
    return str(tags_en or ""), str(tags_cn or "")


def _clear_firewall_session_state() -> None:
    """Clears all Semantic Firewall UI session state keys."""
    for key in list(st.session_state.keys()):
        if key.startswith("fw_") or key == "semantic_firewall_instance":
            del st.session_state[key]


def _render_reset_controls(fw: SemanticSecurityFirewall) -> None:
    """Renders the two-tier Reset Test Data controls with backup & confirmation."""
    with st.expander("🗑️ Reset Test Data (Fresh Session / Policy Reset)", expanded=False):
        st.caption(
            "Download a backup of your audit history before resetting. "
            "Option 1 clears test history while keeping custom policies; Option 2 also restores default policies."
        )
        all_events = fw.get_events()
        if all_events:
            bk1, bk2 = st.columns(2)
            with bk1:
                st.download_button(
                    "📥 Backup Audit Log (JSON - UTC)",
                    data=fw.logger.export_json(all_events),
                    file_name="semantic_firewall_backup.json",
                    mime="application/json",
                    key="fw_reset_backup_json",
                )
            with bk2:
                st.download_button(
                    "📥 Backup Audit Log (CSV)",
                    data=fw.logger.export_csv(all_events),
                    file_name="semantic_firewall_backup.csv",
                    mime="text/csv",
                    key="fw_reset_backup_csv",
                )

        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**Option 1: Reset Test History (Keep Policies)**")
            st.caption("Deletes batches, security events, human reviews, and stored review images.")
            confirm_hist = st.checkbox("Confirm test history deletion", key="fw_confirm_reset_history")
            if st.button("🧹 Reset Test History", key="fw_reset_history_btn", disabled=not confirm_hist, use_container_width=True):
                try:
                    fw.reset_test_history()
                    _clear_firewall_session_state()
                    st.rerun()
                except StoragePersistenceError as exc:
                    st.error(f"Reset failed: {exc}")

        with rc2:
            st.markdown("**Option 2: Reset Everything (Including Policies)**")
            st.caption("Deletes all test history AND restores default policy profiles and rules.")
            confirm_all = st.checkbox("Confirm full reset (including custom policies)", key="fw_confirm_reset_all")
            if st.button("⚠️ Reset Everything", key="fw_reset_all_btn", disabled=not confirm_all, use_container_width=True):
                try:
                    fw.reset_all_data()
                    _clear_firewall_session_state()
                    st.rerun()
                except StoragePersistenceError as exc:
                    st.error(f"Full reset failed: {exc}")


def _get_firewall() -> SemanticSecurityFirewall:
    if "semantic_firewall_instance" not in st.session_state:
        st.session_state["semantic_firewall_instance"] = SemanticSecurityFirewall()
    return st.session_state["semantic_firewall_instance"]


def _render_workflow_strip(
    has_upload: bool,
    last_res: Optional[FirewallResult],
) -> None:
    """Renders the compact 5-stage horizontal mission-control pipeline."""
    stages = [
        "1. IMAGE INPUT",
        "2. RAM++ INFERENCE",
        "3. POLICY EVALUATION",
        "4. ENFORCEMENT",
        "5. AUDIT",
    ]
    classes = ["fw-stage"] * 5
    if last_res is not None:
        if last_res.final_decision == RequestDecision.ERROR:
            classes[0] = "fw-stage fw-stage-done" if has_upload else "fw-stage fw-stage-err"
            classes[1] = "fw-stage fw-stage-err"
            classes[4] = "fw-stage fw-stage-done"
        else:
            classes = ["fw-stage fw-stage-done"] * 5
            if last_res.final_decision == RequestDecision.REVIEW_REQUIRED:
                classes[3] = "fw-stage fw-stage-active"
            elif last_res.final_decision == RequestDecision.BLOCK:
                classes[3] = "fw-stage fw-stage-err"
    elif has_upload:
        classes[0] = "fw-stage fw-stage-done"
        classes[1] = "fw-stage fw-stage-active"
    else:
        classes[0] = "fw-stage fw-stage-active"

    parts = ['<div class="fw-pipeline">']
    for i, label in enumerate(stages):
        parts.append(f'<div class="{classes[i]}">{html.escape(label)}</div>')
        if i < len(stages) - 1:
            parts.append('<div class="fw-arrow">→</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _render_event_audit_detail(ev: SecurityEvent, key_prefix: str, fw: SemanticSecurityFirewall) -> None:
    """Renders original-resolution image preview + separated A/B/C audit records."""
    det_img_col, det_info_col = st.columns([1, 1.45])
    with det_img_col:
        st.markdown('<div class="fw-sec-label">ORIGINAL IMAGE PREVIEW</div>', unsafe_allow_html=True)
        preview_img = fw.storage.load_review_image(ev.image_ref)
        if preview_img is not None:
            w, h = preview_img.size
            st.image(
                preview_img,
                caption=f"{ev.filename or ev.request_id} · {w}×{h}",
                use_container_width=True,
            )
        else:
            st.error(
                f"Original image unavailable (image_id: {ev.image_ref or 'none'}). "
                "No fallback image is substituted."
            )

    with det_info_col:
        st.markdown(
            f"""
            <div class="fw-panel" style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;line-height:1.55;">
                <div class="fw-sec-label">A. INITIAL INFERENCE &amp; POLICY EVALUATION</div>
                <div>FILE: <span style="color:#e7eef3;">{html.escape(ev.filename or '—')}</span> ·
                     REQUEST ID: <span style="color:#e7eef3;">{html.escape(ev.request_id)}</span> ·
                     BATCH: <span style="color:#5cc8d7;">{html.escape(ev.batch_id or '—')}</span></div>
                <div>INITIAL DECISION: <span style="color:#5cc8d7;">{html.escape(ev.initial_decision)}</span> ·
                     POLICY: <span style="color:#e7eef3;">{html.escape(ev.policy_id)} v{html.escape(ev.policy_version)}</span></div>
                <div>TIMESTAMP: <span style="color:#8394a1;">{html.escape(format_local_timestamp(ev.timestamp))}</span>
                     <span style="color:#5c6b77;">({html.escape(ev.timestamp)} UTC)</span></div>
                <div style="margin-top:6px;"><strong>Original Tags:</strong> {_render_pills(ev.original_tags, "fw-pill-info")}</div>
                <div><strong>Initially Allowed:</strong> {_render_pills(ev.initially_allowed_tags, "fw-pill-allow")}</div>
                <div><strong>Initially Held:</strong> {_render_pills(ev.initially_held_tags, "fw-pill-hold")}</div>
                <div><strong>Initially Blocked:</strong> {_render_pills(ev.initially_blocked_tags, "fw-pill-block")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="fw-sec-label">B. HUMAN REVIEW HISTORY</div>', unsafe_allow_html=True)
    if ev.review_actions:
        rev_rows = [
            {
                "Review ID": r.review_id,
                "Request ID": r.request_id or ev.request_id,
                "Tag": r.tag,
                "Action": r.action,
                "Operator": r.reviewer,
                "Notes": r.reason,
                f"Review Time ({get_local_timezone_label()})": format_local_timestamp(r.timestamp),
            }
            for r in ev.review_actions
        ]
        st.dataframe(pd.DataFrame(rev_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No human review actions recorded for this request.")

    st.markdown(
        f"""
        <div class="fw-panel" style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;line-height:1.55;">
            <div class="fw-sec-label">C. FINAL DISPOSITION</div>
            <div>FINAL OUTCOME: <span style="color:#e8a33d;font-weight:600;">{html.escape(ev.final_outcome)}</span> ·
                 COMPLETION: <span style="color:#8394a1;">{html.escape(format_local_timestamp(ev.completion_timestamp))}</span></div>
            <div style="margin-top:6px;"><strong>Final Released:</strong> {_render_pills(ev.released_tags, "fw-pill-allow")}</div>
            <div><strong>Human-Approved:</strong> {_render_pills(ev.human_approved_tags, "fw-pill-allow")}</div>
            <div><strong>Human-Rejected:</strong> {_render_pills(ev.rejected_tags, "fw-pill-block")}</div>
            <div><strong>Final Held (Pending):</strong> {_render_pills(ev.held_tags, "fw-pill-hold")}</div>
            <div><strong>Final Blocked / Rejected:</strong> {_render_pills(ev.blocked_tags, "fw-pill-block")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ev.held_tags:
        st.markdown('<div class="fw-sec-label">INLINE HUMAN REVIEW (PENDING TAGS)</div>', unsafe_allow_html=True)
        ir1, ir2, ir3 = st.columns([1, 1, 1.4])
        with ir1:
            sel_tag = st.selectbox("Tag", options=ev.held_tags, key=f"{key_prefix}_tag")
        with ir2:
            op_id = st.text_input("Operator", value="operator", key=f"{key_prefix}_op")
        with ir3:
            notes = st.text_input("Review Notes", placeholder="Rationale...", key=f"{key_prefix}_notes")
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("✅ Approve Held Tag", key=f"{key_prefix}_approve", use_container_width=True):
                try:
                    updated = fw.review_held_tag(ev.event_id, sel_tag, approve=True, reason=notes, reviewer=op_id)
                    if updated is None:
                        st.error(f"Could not approve '{sel_tag}': tag is no longer pending on {ev.event_id}.")
                    else:
                        st.rerun()
                except StoragePersistenceError as exc:
                    st.error(f"Could not save human review decision: {exc}")
        with bc2:
            if st.button("⛔ Reject Held Tag", key=f"{key_prefix}_reject", use_container_width=True):
                try:
                    updated = fw.review_held_tag(ev.event_id, sel_tag, approve=False, reason=notes, reviewer=op_id)
                    if updated is None:
                        st.error(f"Could not reject '{sel_tag}': tag is no longer pending on {ev.event_id}.")
                    else:
                        st.rerun()
                except StoragePersistenceError as exc:
                    st.error(f"Could not save human review decision: {exc}")


def _render_single_image_mode(fw: SemanticSecurityFirewall, last_res: Optional[FirewallResult]) -> None:
    col_left, col_right = st.columns([1, 1.45])

    with col_left:
        st.markdown('<div class="fw-sec-label">C. IMAGE INSPECTION & VALIDATION</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload Image (JPG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="fw_image_uploader",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            val_preview = validate_image_input(raw_bytes, filename=uploaded.name)
            if val_preview.valid and val_preview.rgb_image is not None:
                st.image(val_preview.rgb_image, caption=f"Validated RGB: {val_preview.filename}", use_container_width=True)
                st.markdown(
                    f"""
                    <div class="fw-panel" style="font-family:'IBM Plex Mono',monospace;font-size:0.76rem;line-height:1.55;">
                        <div>FILE: <span style="color:#e7eef3;">{html.escape(val_preview.filename)}</span></div>
                        <div>FORMAT: <span style="color:#5cc8d7;">{val_preview.format}</span> · DIM: <span style="color:#5cc8d7;">{val_preview.width}×{val_preview.height}</span> · SIZE: <span style="color:#5cc8d7;">{val_preview.file_size_bytes / 1024:.1f} KB</span></div>
                        <div>SHA-256: <span style="color:#8394a1;">{val_preview.sha256[:28]}…</span></div>
                        <div>VALIDATION: <span style="color:#46c46f;font-weight:600;">PASS (RGB READY)</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.error(f"Input Validation Rejected: {val_preview.error}")

            if st.button("🛡️ Run RAM++ Inference & Enforce Policy", type="primary", key="fw_run_enforce_btn", use_container_width=True):
                with st.spinner("Validating input, running RAM++ inference, and enforcing policy..."):
                    try:
                        val_res, fw_res = fw.inspect_and_enforce(
                            image_bytes=raw_bytes,
                            filename=uploaded.name,
                            infer_fn=_run_real_ram_inference,
                            model_identity="RAM++_SwinLarge_Official (ram_plus)",
                        )
                        st.session_state["fw_last_val"] = val_res.to_metadata_dict()
                        st.session_state["fw_last_result"] = fw_res
                        st.rerun()
                    except StoragePersistenceError as exc:
                        st.error(f"Event could not be persisted to audit storage: {exc}")
        else:
            st.markdown(
                '<div class="fw-panel-sub" style="color:#8394a1;font-size:0.82rem;">'
                'Upload an image to validate format, dimensions, and SHA-256 integrity before RAM++ inference.'
                '</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        if last_res is not None:
            st.markdown('<div class="fw-sec-label">D. RAM++ MODEL INFERENCE (ORIGINAL UNFILTERED OUTPUT)</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="fw-panel fw-group-info">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.74rem;color:#8394a1;margin-bottom:6px;">
                        MODEL: <span style="color:#5cc8d7;">{html.escape(last_res.model_identity)}</span> ·
                        RETURNED TAGS: <span style="color:#e7eef3;">{len(last_res.original_tags)}</span> ·
                        TIME: <span style="color:#e7eef3;">{html.escape(format_local_timestamp(last_res.timestamp))}</span>
                    </div>
                    {_render_pills(last_res.original_tags, "fw-pill-info")}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div class="fw-sec-label">F. POLICY ENFORCEMENT RESULT (DOWNSTREAM GATE)</div>', unsafe_allow_html=True)
            dec_val = last_res.final_decision.value
            outcome_val = last_res.final_outcome.value
            dec_color = {
                "ALLOWED": "#46c46f",
                "PARTIALLY_ALLOWED": "#5cc8d7",
                "HELD": "#e8a33d",
                "BLOCKED": "#ff5c5c",
                "ERROR": "#ff5c5c",
            }.get(outcome_val, "#5cc8d7")

            downstream_note = (
                "Image ALLOWED — all tags released to downstream consumer."
                if outcome_val == "ALLOWED"
                else (
                    "Image HELD — 0 tags released pending human review (allowed tags withheld)."
                    if outcome_val == "HELD"
                    else "Image BLOCKED — 0 tags released."
                )
            )

            st.markdown(
                f"""
                <div class="fw-banner fw-banner-{html.escape(outcome_val)}">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                        <div>
                            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.70rem;color:#8394a1;">
                                REQ {html.escape(last_res.request_id)} · POLICY {html.escape(last_res.policy_id)} v{html.escape(last_res.policy_version)} · INITIAL: {html.escape(dec_val)}
                            </div>
                            <div style="font-size:1.15rem;font-weight:700;color:{dec_color};margin-top:2px;">
                                FINAL OUTCOME: {html.escape(outcome_val)}
                            </div>
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.76rem;color:#e7eef3;">
                            {html.escape(downstream_note)}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(
                    f"""
                    <div class="fw-panel fw-group-allow">
                        <div class="fw-sec-label" style="color:#46c46f;">1. ALLOWED TAGS ({len(last_res.allowed_tags)})</div>
                        <div style="font-size:0.72rem;color:#8394a1;margin-bottom:6px;">
                            Released downstream: {len(last_res.released_tags)}
                        </div>
                        {_render_pills(last_res.allowed_tags, "fw-pill-allow")}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g2:
                st.markdown(
                    f"""
                    <div class="fw-panel fw-group-hold">
                        <div class="fw-sec-label" style="color:#e8a33d;">2. HELD TAGS ({len(last_res.held_tags)})</div>
                        <div style="font-size:0.72rem;color:#8394a1;margin-bottom:6px;">
                            Not released · Awaiting review
                        </div>
                        {_render_pills(last_res.held_tags, "fw-pill-hold")}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g3:
                st.markdown(
                    f"""
                    <div class="fw-panel fw-group-block">
                        <div class="fw-sec-label" style="color:#ff5c5c;">3. BLOCKED TAGS ({len(last_res.blocked_tags)})</div>
                        <div style="font-size:0.72rem;color:#8394a1;margin-bottom:6px;">
                            Not released · Policy restricted
                        </div>
                        {_render_pills(last_res.blocked_tags, "fw-pill-block")}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption("Note: A policy decision reflects configured organizational rules, not proof of an adversarial attack.")

            if last_res.decision_reasons:
                with st.expander("Decision Reasons & Policy Rule Trace", expanded=True):
                    for r in last_res.decision_reasons:
                        st.write(f"- {r}")
            if last_res.tag_details:
                with st.expander("Per-Tag Rule Evaluation Table", expanded=False):
                    st.dataframe(
                        pd.DataFrame([d.to_dict() for d in last_res.tag_details]),
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.markdown('<div class="fw-sec-label">D & F. INFERENCE & ENFORCEMENT OUTPUT</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="fw-panel" style="color:#8394a1;font-size:0.84rem;">
                    <strong style="color:#e7eef3;">Workflow:</strong>
                    Upload image → RAM++ generates discrete tags → Policy engine evaluates tags
                    (<span style="color:#46c46f;">ALLOW</span> / <span style="color:#e8a33d;">HOLD</span> / <span style="color:#ff5c5c;">BLOCK</span>) →
                    Held &amp; blocked tags are withheld from downstream consumers → Security event is logged.
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_batch_mode(fw: SemanticSecurityFirewall) -> None:
    st.markdown('<div class="fw-sec-label">BATCH ZIP INSPECTION & ENFORCEMENT</div>', unsafe_allow_html=True)

    b_col1, b_col2 = st.columns([1.4, 1])
    with b_col1:
        zip_file = st.file_uploader(
            "Upload ZIP Archive of Images (JPG, JPEG, PNG, WEBP, BMP)",
            type=["zip"],
            key="fw_batch_zip_uploader",
        )
    with b_col2:
        max_images = int(
            st.number_input(
                "Max Images per Batch",
                min_value=1,
                max_value=500,
                value=DEFAULT_MAX_BATCH_IMAGES,
                step=10,
                key="fw_batch_max_images",
            )
        )

    if zip_file is not None:
        zip_bytes = zip_file.getvalue()
        inspection = inspect_zip_archive(zip_bytes, max_images=max_images)
        if not inspection.valid:
            st.error(f"ZIP Security / Validation Rejected Archive: {inspection.error}")
        else:
            st.markdown(
                f"""
                <div class="fw-panel" style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;line-height:1.55;">
                    <div>ARCHIVE: <span style="color:#e7eef3;">{html.escape(zip_file.name)}</span> ·
                         SUPPORTED IMAGES: <span style="color:#46c46f;">{len(inspection.image_entries)}</span> ·
                         UNSUPPORTED SKIPPED: <span style="color:#e8a33d;">{len(inspection.unsupported_entries)}</span></div>
                    <div>COMPRESSED: <span style="color:#5cc8d7;">{inspection.compressed_bytes / 1024:.1f} KB</span> ·
                         UNCOMPRESSED: <span style="color:#5cc8d7;">{inspection.total_uncompressed_bytes / 1024:.1f} KB</span> ·
                         SECURITY CHECK: <span style="color:#46c46f;font-weight:600;">PASS (NO TRAVERSAL / NO NESTED ZIP)</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("🚀 Start Batch RAM++ Inference & Enforcement", type="primary", key="fw_run_batch_btn", use_container_width=True):
                progress_bar = st.progress(0.0)
                progress_box = st.empty()
                total_img = len(inspection.image_entries)

                def _on_progress(processed: int, total: int, validated: int, errors: int, current_name: str) -> None:
                    pct = processed / max(total, 1)
                    remaining = max(total - processed, 0)
                    progress_bar.progress(pct)
                    progress_box.markdown(
                        f"""
                        <div class="fw-panel-sub" style="font-family:'IBM Plex Mono',monospace;font-size:0.74rem;">
                            DISCOVERED: <strong>{total}</strong> · VALIDATED: <strong>{validated}</strong> ·
                            PROCESSED: <strong>{processed}</strong> · REMAINING: <strong>{remaining}</strong> ·
                            ERRORS: <strong style="color:#ff5c5c;">{errors}</strong> ·
                            PROGRESS: <strong style="color:#5cc8d7;">{pct * 100:.0f}%</strong>
                            <div style="color:#8394a1;margin-top:3px;">Current: {html.escape(current_name)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                try:
                    summary, _ = fw.run_zip_batch(
                        zip_bytes=zip_bytes,
                        archive_name=zip_file.name,
                        infer_fn=_run_real_ram_inference,
                        model_identity="RAM++_SwinLarge_Official (ram_plus)",
                        max_images=max_images,
                        progress_callback=_on_progress,
                    )
                    st.session_state["fw_active_batch_id"] = summary.batch_id
                    st.session_state["fw_batch_select"] = summary.batch_id
                    st.success(f"Batch {summary.batch_id} completed ({summary.processed_count}/{summary.supported_count} processed).")
                    st.rerun()
                except ZipSecurityError as exc:
                    st.error(f"Batch aborted by ZIP security check: {exc}")
                except StoragePersistenceError as exc:
                    st.error(f"Batch persistence failed (existing audit records preserved): {exc}")

    # ── Batch Results Dashboard (persisted source of truth) ──────────────────
    batches = fw.get_batches()
    if not batches:
        st.info("No batch runs recorded yet. Upload a ZIP archive above to run batch inspection.")
        return

    batch_map: Dict[str, BatchSummary] = {b.batch_id: b for b in batches}
    default_bid = st.session_state.get("fw_active_batch_id")
    batch_ids = list(batch_map.keys())
    sel_idx = batch_ids.index(default_bid) if default_bid in batch_ids else 0
    selected_bid = st.selectbox(
        "Select Batch Run",
        options=batch_ids,
        index=sel_idx,
        format_func=lambda bid: (
            f"{'[CURRENT RUN] ' if bid == default_bid else '[HISTORICAL] '}"
            f"{bid} · {batch_map[bid].archive_name} · "
            f"{batch_map[bid].processed_count} images · "
            f"{format_local_timestamp(batch_map[bid].created_at_utc)}"
        ),
        key="fw_batch_select",
    )
    st.session_state["fw_active_batch_id"] = selected_bid
    batch = batch_map[selected_bid]
    batch_events = fw.get_batch_events(selected_bid)
    counts = compute_outcome_counts(batch_events)

    st.markdown(
        f"""
        <div class="fw-strip">
            <div class="fw-metric">
                <div class="fw-metric-label">Total Images</div>
                <div class="fw-metric-val">{len(batch_events)}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Fully Allowed</div>
                <div class="fw-metric-val" style="color:#46c46f;">{counts[FinalOutcome.ALLOWED.value]}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Held</div>
                <div class="fw-metric-val" style="color:#e8a33d;">{counts[FinalOutcome.HELD.value]}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Blocked</div>
                <div class="fw-metric-val" style="color:#ff5c5c;">{counts[FinalOutcome.BLOCKED.value]}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Errors</div>
                <div class="fw-metric-val" style="color:#ff5c5c;">{counts[FinalOutcome.ERROR.value]}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if batch.unsupported_files:
        with st.expander(f"Unsupported Files Skipped ({len(batch.unsupported_files)})", expanded=False):
            for fname in batch.unsupported_files:
                st.write(f"- {fname}")

    # Filter & search per-image results
    bf1, bf2, bf3 = st.columns([1.2, 1.2, 1])
    with bf1:
        fn_search = st.text_input("Search Filename", placeholder="e.g. street.jpg", key="fw_batch_fn_filter").strip().lower()
    with bf2:
        tag_search = st.text_input("Search Tag", placeholder="e.g. knife, car", key="fw_batch_tag_filter").strip().lower()
    with bf3:
        outcome_filter = st.selectbox(
            "Filter Final Decision",
            options=["ALL", "ALLOWED", "HELD", "BLOCKED", "ERROR"],
            key="fw_batch_outcome_filter",
        )

    filtered_batch_events: List[SecurityEvent] = []
    for ev in batch_events:
        if outcome_filter != "ALL" and ev.final_outcome != outcome_filter:
            continue
        if fn_search and fn_search not in (ev.filename or "").lower():
            continue
        if tag_search and not any(tag_search in t.lower() for t in ev.original_tags):
            continue
        filtered_batch_events.append(ev)

    if filtered_batch_events:
        rows = [
            {
                "Filename": ev.filename or ev.request_id,
                "Request ID": ev.request_id,
                "Original Tags": ", ".join(ev.original_tags),
                "Released Tags": ", ".join(ev.released_tags),
                "Held Tags": ", ".join(ev.held_tags),
                "Rejected Tags": ", ".join(ev.rejected_tags),
                "Final Decision": ev.final_outcome,
                "Processing Time": f"{ev.processing_time_ms:.1f} ms" if ev.processing_time_ms is not None else "—",
                "Review Status": ev.review_status,
            }
            for ev in filtered_batch_events
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        ev_lookup = {ev.event_id: ev for ev in filtered_batch_events}
        selected_eid = st.selectbox(
            "Inspect / Review Image from Batch",
            options=list(ev_lookup.keys()),
            format_func=lambda eid: f"{ev_lookup[eid].filename or eid} · {ev_lookup[eid].request_id} · {ev_lookup[eid].final_outcome}",
            key="fw_batch_inspect_select",
        )
        _render_event_audit_detail(ev_lookup[selected_eid], key_prefix=f"batch_ev_{selected_eid}", fw=fw)
    else:
        st.info("No batch images match the selected filters.")

    ex1, ex2 = st.columns(2)
    with ex1:
        st.download_button(
            "📥 Export Batch (CSV)",
            data=fw.logger.export_batch_csv(batch, batch_events),
            file_name=f"{batch.batch_id}_results.csv",
            mime="text/csv",
            key="fw_batch_export_csv",
        )
    with ex2:
        st.download_button(
            "📥 Export Batch (JSON - UTC)",
            data=fw.logger.export_batch_json(batch, batch_events),
            file_name=f"{batch.batch_id}_results.json",
            mime="application/json",
            key="fw_batch_export_json",
        )


def render_semantic_firewall_workspace() -> None:
    """Renders the SEMANTIC SECURITY FIREWALL workspace inside ModelShield."""
    kit.inject_css()
    _inject_firewall_css()
    fw = _get_firewall()
    health = fw.get_health()
    profile = fw.get_active_profile()
    last_res: Optional[FirewallResult] = st.session_state.get("fw_last_result")
    tz_label = get_local_timezone_label()

    # ── A. Topbar & Workspace Header ─────────────────────────────────────────
    st.markdown(
        f"""
        <div class="fw-root">
            <div class="fw-topbar">
                <div>
                    <div class="fw-kicker">MODELSHIELD // BLUE TEAM RUNTIME POLICY GATE</div>
                    <div class="fw-title">SEMANTIC SECURITY FIREWALL</div>
                    <div class="fw-desc">
                        Enforces tag-level ALLOW, HOLD, and BLOCK policies between RAM++ inference and downstream consumers.
                    </div>
                </div>
                <div style="text-align:right;font-family:'IBM Plex Mono',monospace;font-size:0.74rem;">
                    <span class="fw-pill fw-pill-allow">GATE: {html.escape(health.status)}</span>
                    <span class="fw-pill fw-pill-info">POLICY: {html.escape(profile.policy_id)} v{html.escape(profile.version)}</span>
                    <span class="fw-pill">TZ: {html.escape(tz_label)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_workflow_strip(
        has_upload=st.session_state.get("fw_image_uploader") is not None,
        last_res=last_res,
    )

    # ── B. Security Summary Strip (persisted events single source of truth) ──
    st.markdown(
        f"""
        <div class="fw-strip">
            <div class="fw-metric">
                <div class="fw-metric-label">Total Requests</div>
                <div class="fw-metric-val">{health.total_requests}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Allowed</div>
                <div class="fw-metric-val" style="color:#46c46f;">{health.allowed_requests}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Held</div>
                <div class="fw-metric-val" style="color:#e8a33d;">{health.held_requests}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Blocked</div>
                <div class="fw-metric-val" style="color:#ff5c5c;">{health.blocked_requests}</div>
            </div>
            <div class="fw-metric">
                <div class="fw-metric-label">Errors</div>
                <div class="fw-metric-val" style="color:#ff5c5c;">{health.error_requests}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_reset_controls(fw)

    tab_inspect, tab_policy, tab_review, tab_audit = st.tabs([
        "🔍 Inspection & Enforcement",
        "⚙️ Policy Configuration",
        "👤 Human Review",
        "📜 Security Event Log",
    ])

    # =========================================================================
    # TAB 1: INSPECTION & ENFORCEMENT (SINGLE IMAGE OR BATCH ZIP)
    # =========================================================================
    with tab_inspect:
        mode = st.radio(
            "Inspection Mode",
            options=["🖼️ Single Image", "📦 Batch Testing (ZIP)"],
            horizontal=True,
            key="fw_inspection_mode",
        )
        if mode == "🖼️ Single Image":
            _render_single_image_mode(fw, last_res)
        else:
            _render_batch_mode(fw)

    # =========================================================================
    # TAB 2: E. POLICY CONFIGURATION
    # =========================================================================
    with tab_policy:
        st.markdown('<div class="fw-sec-label">E. SECURITY POLICY CONFIGURATION</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="fw-precedence">
                <span style="color:#8394a1;">RULE PRECEDENCE:</span>
                <span class="fw-pill fw-pill-block">1. BLOCK (Highest)</span>
                <span style="color:#8394a1;">&gt;</span>
                <span class="fw-pill fw-pill-hold">2. HOLD (Review)</span>
                <span style="color:#8394a1;">&gt;</span>
                <span class="fw-pill fw-pill-allow">3. ALLOW (Default)</span>
                <span style="color:#8394a1;margin-left:auto;">Persisted as safe JSON</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        profiles = fw.list_profiles()
        prof_ids = list(profiles.keys())
        sel_idx = prof_ids.index(profile.policy_id) if profile.policy_id in prof_ids else 0
        chosen_pid = st.selectbox(
            "Active Policy Profile",
            options=prof_ids,
            index=sel_idx,
            format_func=lambda pid: f"{profiles[pid].name} ({pid} · v{profiles[pid].version})",
            key="fw_policy_profile_select",
        )
        if chosen_pid != profile.policy_id:
            fw.set_active_profile(chosen_pid)
            st.rerun()

        st.caption(
            f"{profile.description} · Block entire request on any BLOCK tag: **{profile.block_request_on_blocked_tag}**"
        )

        col_r1, col_r2 = st.columns([1.2, 1])
        with col_r1:
            st.markdown("**Add or Update Tag Rule**")
            new_tag = st.text_input("Tag (normalized lowercase)", placeholder="e.g. knife, drone, person", key="fw_rule_tag_input")
            new_dec = st.selectbox("Decision", ["ALLOW", "HOLD", "BLOCK"], index=1, key="fw_rule_dec_select")
            new_reason = st.text_input("Policy Reason", placeholder="Optional rationale for audit log", key="fw_rule_reason_input")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("Save Rule", type="primary", key="fw_save_rule_btn", use_container_width=True):
                    if new_tag.strip():
                        fw.add_or_update_rule(new_tag.strip(), RuleDecision(new_dec), new_reason.strip())
                        st.success(f"Saved {new_dec} rule for '{new_tag.strip().lower()}'.")
                        st.rerun()
                    else:
                        st.warning("Enter a non-empty tag.")
            with rc2:
                if st.button("Restore Default Profiles", key="fw_restore_defaults_btn", use_container_width=True):
                    fw.restore_default_profiles()
                    st.success("Restored default policy profiles.")
                    st.rerun()

        with col_r2:
            st.markdown("**Remove Tag Rule**")
            rule_keys = sorted(profile.rules.keys())
            if rule_keys:
                rm_tag = st.selectbox("Select Rule to Remove", options=rule_keys, key="fw_remove_rule_select")
                if st.button("Remove Selected Rule", key="fw_remove_rule_btn", use_container_width=True):
                    fw.remove_rule(rm_tag)
                    st.success(f"Removed rule for '{rm_tag}'.")
                    st.rerun()
            else:
                st.info("No explicit tag rules configured in this profile.")

        st.markdown('<div class="fw-sec-label" style="margin-top:8px;">ACTIVE PROFILE RULES</div>', unsafe_allow_html=True)
        if profile.rules:
            rule_rows = [r.to_dict() for r in sorted(profile.rules.values(), key=lambda x: x.tag)]
            st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Profile has no explicit rules; all tags use the default decision.")

    # =========================================================================
    # TAB 3: G. HUMAN REVIEW (PENDING REVIEWS ONLY)
    # =========================================================================
    with tab_review:
        st.markdown('<div class="fw-sec-label">G. HUMAN REVIEW QUEUE (PENDING HELD TAGS ONLY)</div>', unsafe_allow_html=True)
        st.caption(
            "Completed reviews move out of this queue and remain permanently in the Security Event Log. "
            "Original predicted tags and the initial HOLD policy decision are never overwritten."
        )
        pending_events = [e for e in get_latest_request_events(fw.get_events()) if e.held_tags]
        if not pending_events:
            st.info("No requests currently have pending held tags awaiting human review.")
        else:
            ev_map: Dict[str, SecurityEvent] = {e.event_id: e for e in pending_events}
            sel_eid = st.selectbox(
                "Select Pending Request",
                options=list(ev_map.keys()),
                format_func=lambda eid: (
                    f"{eid} · {ev_map[eid].request_id}"
                    + (f" · [{ev_map[eid].filename}]" if ev_map[eid].filename else "")
                    + f" · Held: {', '.join(ev_map[eid].held_tags)}"
                ),
                key="fw_review_event_select",
            )
            ev = ev_map[sel_eid]
            hr_img_col, hr_info_col = st.columns([1, 1.45])
            with hr_img_col:
                st.markdown('<div class="fw-sec-label">ORIGINAL IMAGE PREVIEW</div>', unsafe_allow_html=True)
                preview_img = fw.storage.load_review_image(ev.image_ref)
                if preview_img is not None:
                    st.image(
                        preview_img,
                        caption=f"{ev.filename or ev.request_id} ({ev.request_id})",
                        use_container_width=True,
                    )
                else:
                    st.warning("Original image preview unavailable (not stored or pruned by retention policy).")

            with hr_info_col:
                hold_reasons_html = "".join(
                    f"<div>• <strong>{html.escape(t)}</strong>: {html.escape(ev.tag_reasons.get(t, 'Held by policy'))}</div>"
                    for t in ev.held_tags
                )
                st.markdown(
                    f"""
                    <div class="fw-panel">
                        <div class="fw-sec-label">INITIAL EVALUATION VS. CURRENT DISPOSITION</div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.74rem;color:#8394a1;margin-bottom:6px;">
                            FILE: <span style="color:#e7eef3;">{html.escape(ev.filename or '—')}</span> ·
                            REQ: <span style="color:#e7eef3;">{html.escape(ev.request_id)}</span> ·
                            BATCH: <span style="color:#5cc8d7;">{html.escape(ev.batch_id or '—')}</span><br/>
                            INITIAL DECISION: <span style="color:#e8a33d;">{html.escape(ev.initial_decision)}</span> ·
                            POLICY: <span style="color:#e7eef3;">{html.escape(ev.policy_id)} v{html.escape(ev.policy_version)}</span> ·
                            STATUS: <span style="color:#e8a33d;">{html.escape(ev.review_status)}</span><br/>
                            TIMESTAMP: {html.escape(format_local_timestamp(ev.timestamp))}
                        </div>
                        <div style="margin-bottom:6px;"><strong>Original Model Tags:</strong> {_render_pills(ev.original_tags, "fw-pill-info")}</div>
                        <div style="margin-bottom:6px;"><strong>Allowed / Released:</strong> {_render_pills(ev.released_tags, "fw-pill-allow")}</div>
                        <div style="margin-bottom:6px;"><strong>Held (Pending Review):</strong> {_render_pills(ev.held_tags, "fw-pill-hold")}</div>
                        <div style="margin-bottom:6px;"><strong>Previously Blocked / Rejected:</strong> {_render_pills(ev.blocked_tags, "fw-pill-block")}</div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.73rem;color:#e8a33d;margin-top:6px;">
                            <strong>Hold Reasons:</strong>{hold_reasons_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            rev_tag = st.selectbox("Held Tag to Review", options=ev.held_tags, key="fw_review_tag_select")
            st.markdown(
                f"""
                <div class="fw-panel-sub" style="font-family:'IBM Plex Mono',monospace;font-size:0.80rem;">
                    SELECTED HELD TAG: <span class="fw-pill fw-pill-hold">{html.escape(rev_tag)}</span>
                    · REASON: <span style="color:#e7eef3;">{html.escape(ev.tag_reasons.get(rev_tag, 'Held by policy'))}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            rev_operator = st.text_input("Operator Identity", value="operator", key="fw_reviewer_input")
            rev_reason = st.text_input("Review Notes", placeholder="Document approval or rejection rationale", key="fw_review_reason_input")

            b1, b2 = st.columns(2)
            with b1:
                if st.button("✅ Approve Held Tag (Release)", type="primary", key="fw_approve_tag_btn", use_container_width=True):
                    try:
                        updated = fw.review_held_tag(ev.event_id, rev_tag, approve=True, reason=rev_reason, reviewer=rev_operator)
                        if updated is None:
                            st.error(f"Could not approve '{rev_tag}': tag is no longer pending on {ev.event_id}.")
                        else:
                            st.success(f"Approved '{rev_tag}' on {ev.event_id} (new event {updated.event_id}).")
                            st.rerun()
                    except StoragePersistenceError as exc:
                        st.error(f"Could not save approval: {exc}")
            with b2:
                if st.button("⛔ Reject Held Tag (Block)", key="fw_reject_tag_btn", use_container_width=True):
                    try:
                        updated = fw.review_held_tag(ev.event_id, rev_tag, approve=False, reason=rev_reason, reviewer=rev_operator)
                        if updated is None:
                            st.error(f"Could not reject '{rev_tag}': tag is no longer pending on {ev.event_id}.")
                        else:
                            st.warning(f"Rejected '{rev_tag}' on {ev.event_id} (new event {updated.event_id}).")
                            st.rerun()
                    except StoragePersistenceError as exc:
                        st.error(f"Could not save rejection: {exc}")

            if ev.review_actions:
                st.markdown('<div class="fw-sec-label" style="margin-top:8px;">PRIOR REVIEW ACTIONS ON THIS REQUEST</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame([r.to_dict() for r in ev.review_actions]), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: H. SECURITY EVENT LOG
    # =========================================================================
    with tab_audit:
        st.markdown('<div class="fw-sec-label">H. SECURITY EVENT AUDIT LOG</div>', unsafe_allow_html=True)
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            dec_filter = st.selectbox(
                "Final Outcome",
                options=["ALL", "ALLOWED", "HELD", "BLOCKED", "ERROR"],
                key="fw_log_dec_filter",
            )
        with fc2:
            init_filter = st.selectbox(
                "Initial Decision",
                options=["ALL", "ALLOW", "REVIEW_REQUIRED", "BLOCK", "ERROR"],
                key="fw_log_init_filter",
            )
        with fc3:
            rev_filter = st.selectbox(
                "Review Status",
                options=["ALL", "PENDING_REVIEW", "REVIEWED", "NO_REVIEW_REQUIRED"],
                key="fw_log_rev_filter",
            )

        fq1, fq2 = st.columns(2)
        with fq1:
            req_query = st.text_input("Filter by Request ID / Event ID", placeholder="req-... or evt-...", key="fw_log_req_filter")
        with fq2:
            batch_query = st.text_input("Filter by Batch ID", placeholder="batch-...", key="fw_log_batch_filter")

        events = fw.get_events(
            decision_filter=dec_filter,
            initial_decision_filter=init_filter,
            review_status_filter=rev_filter,
            batch_id_query=batch_query,
            request_id_query=req_query,
        )
        st.caption(
            f"Showing **{len(events)}** matching audit event(s). "
            f"Displayed times in **{tz_label}**; JSON exports preserve **UTC** timestamps."
        )

        if events:
            table_rows = []
            for e in events:
                last_rev = e.review_actions[-1] if e.review_actions else None
                if e.event_type == "HUMAN_REVIEW":
                    review_action_str = f"{e.review_action_type}:{e.reviewed_tag}"
                    operator_str = last_rev.reviewer if last_rev else "—"
                    transition_str = f"{e.previous_disposition} → {e.new_disposition}"
                else:
                    review_action_str = "—"
                    operator_str = "—"
                    transition_str = "—"
                table_rows.append(
                    {
                        "Event ID": e.event_id,
                        "Type": e.event_type,
                        f"Timestamp ({tz_label})": format_local_timestamp(e.timestamp),
                        "Request ID": e.request_id,
                        "Batch ID": e.batch_id or "—",
                        "Initial Decision": e.initial_decision,
                        "Final Outcome": e.final_outcome,
                        "Transition": transition_str,
                        "Blocked / Rejected Tags": ", ".join(e.blocked_tags) if e.blocked_tags else "—",
                        "Review Action": review_action_str,
                        "Operator": operator_str,
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            with st.expander("Expandable Technical & Audit Details (Records A / B / C)", expanded=False):
                ev_map_audit = {e.event_id: e for e in events}
                sel_audit_eid = st.selectbox(
                    "Select Event to Inspect",
                    options=list(ev_map_audit.keys()),
                    format_func=lambda eid: f"{eid} · {ev_map_audit[eid].request_id} · {ev_map_audit[eid].final_outcome}",
                    key="fw_audit_detail_select",
                )
                _render_event_audit_detail(ev_map_audit[sel_audit_eid], key_prefix=f"audit_ev_{sel_audit_eid}", fw=fw)

            ex1, ex2 = st.columns(2)
            with ex1:
                st.download_button(
                    "📥 Export Events (JSON - UTC)",
                    data=fw.logger.export_json(events),
                    file_name="semantic_firewall_events.json",
                    mime="application/json",
                    key="fw_export_json_btn",
                )
            with ex2:
                st.download_button(
                    "📥 Export Events (CSV)",
                    data=fw.logger.export_csv(events),
                    file_name="semantic_firewall_events.csv",
                    mime="text/csv",
                    key="fw_export_csv_btn",
                )
        else:
            st.info("No security events recorded yet matching the selected filters.")
