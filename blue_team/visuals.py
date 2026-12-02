"""Distinctive graphical components and real-data analytical charts for the Blue Team Clearance Center."""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from blue_team.models import (
    AdmissionDecision,
    AdmissionPolicy,
    ModelRecord,
    ModelStatus,
    PassportStatus,
    PolicyEvaluationResult,
    SecurityEvidenceRecord,
    SecurityEvent,
    SecurityPassport,
    parse_iso_utc,
)
from ui.theme import MONO_STACK, P, render_plotly

_STATUS_COLOR = {
    "PASS": P["green"],
    "ADMIT": P["green"],
    "ACTIVE": P["green"],
    "APPROVED": P["green"],
    "WARN": P["amber"],
    "STALE": P["amber"],
    "EXPIRED": P["amber"],
    "FAIL": P["red"],
    "DENY": P["red"],
    "QUARANTINE": P["red"],
    "QUARANTINED": P["red"],
    "REVOKED": P["red"],
    "REJECTED": P["red"],
    "NOT_RUN": P["muted"],
    "OPTIONAL": P["muted"],
    "MISSING": P["red"],
    "PENDING": P["cyan"],
    "REGISTERED": P["cyan"],
}


def _tone(status: str) -> str:
    return _STATUS_COLOR.get(str(status).upper(), P["muted"])


def _render_html(markup: str) -> None:
    """Render HTML/SVG without leading indentation or blank lines so Markdown never treats it as code."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_clearance_css() -> None:
    st.markdown(
        f"""
        <style>
        .cc-journey-wrap {{
            background: {P["panel"]};
            border: 1px solid {P["border"]};
            border-radius: 3px;
            padding: 14px 14px 10px 14px;
            margin-bottom: 10px;
        }}
        .cc-journey-grid {{
            display: grid;
            grid-template-columns: repeat(7, minmax(0, 1fr));
            gap: 8px;
            align-items: stretch;
        }}
        .cc-node {{
            background: {P["bg_alt"]};
            border: 1px solid {P["border"]};
            border-radius: 3px;
            padding: 10px 8px;
            text-align: center;
            position: relative;
        }}
        .cc-node.selected {{
            box-shadow: 0 0 0 1px {P["cyan"]}, 0 0 14px rgba(92,200,215,0.16);
            background: {P["panel_hi"]};
        }}
        .cc-node-icon {{
            font-size: 16px;
            line-height: 1.1;
            margin-bottom: 4px;
        }}
        .cc-node-step {{
            font-family: {MONO_STACK};
            font-size: 8.5px;
            letter-spacing: 0.08em;
            color: {P["muted"]};
            text-transform: uppercase;
        }}
        .cc-node-title {{
            font-size: 11px;
            font-weight: 600;
            color: {P["text_hi"]};
            margin: 3px 0 6px 0;
            line-height: 1.25;
        }}
        .cc-pill {{
            display: inline-block;
            font-family: {MONO_STACK};
            font-size: 8.5px;
            font-weight: 600;
            padding: 2px 6px;
            border-radius: 2px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}
        .cc-cred {{
            background: radial-gradient(circle at 88% 18%, rgba(92,200,215,0.11), transparent 46%),
                        linear-gradient(145deg, {P["panel_hi"]} 0%, {P["panel"]} 72%);
            border: 1px solid {P["border_hi"]};
            border-radius: 4px;
            padding: 16px 18px;
            position: relative;
            overflow: hidden;
        }}
        .cc-cred-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            border-bottom: 1px dashed {P["border_hi"]};
            padding-bottom: 10px;
            margin-bottom: 12px;
        }}
        .cc-cred-seal {{
            font-family: {MONO_STACK};
            font-size: 10px;
            font-weight: 600;
            padding: 5px 10px;
            border-radius: 2px;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }}
        .cc-cred-row {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px 14px;
        }}
        .cc-k {{
            font-family: {MONO_STACK};
            font-size: 8.5px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {P["muted"]};
        }}
        .cc-v {{
            font-family: {MONO_STACK};
            font-size: 11px;
            color: {P["text_hi"]};
            margin-top: 2px;
        }}
        .cc-bar-bg {{
            width: 100%;
            height: 6px;
            background: {P["bg"]};
            border: 1px solid {P["border"]};
            border-radius: 2px;
            overflow: hidden;
            margin-top: 8px;
        }}
        .cc-spotlight {{
            background: {P["panel_hi"]};
            border: 1px solid {P["border_hi"]};
            border-left: 3px solid {P["cyan"]};
            border-radius: 2px;
            padding: 10px 14px;
            margin: 6px 0 14px 0;
        }}
        @media (max-width: 1024px) {{
            .cc-journey-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .cc-cred-row {{ grid-template-columns: 1fr; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_journey_stages(
    model: Optional[ModelRecord],
    evaluation: Optional[PolicyEvaluationResult],
    passport: Optional[SecurityPassport],
    decision: Optional[AdmissionDecision],
) -> List[Dict[str, Any]]:
    """Map real backend state into the 7-stage visual security clearance journey."""
    if model is None:
        return [
            {"id": "arrive", "icon": "📦", "title": "Model Arrives", "status": "PENDING", "plain": "Register or select a model checkpoint to begin.", "detail": "No model selected."},
            {"id": "identity", "icon": "🪪", "title": "Identity Verified", "status": "NOT_RUN", "plain": "Awaiting model identity & provenance.", "detail": ""},
            {"id": "inspect", "icon": "🔬", "title": "Artifact Inspected", "status": "NOT_RUN", "plain": "Awaiting static safety & file fingerprint scan.", "detail": ""},
            {"id": "evidence", "icon": "🧬", "title": "Evidence Reviewed", "status": "NOT_RUN", "plain": "Awaiting security gate & ATLAS evidence.", "detail": ""},
            {"id": "passport", "icon": "🛡️", "title": "Passport Issued", "status": "NOT_RUN", "plain": "Awaiting signed security credential.", "detail": ""},
            {"id": "gateway", "icon": "🚧", "title": "Gateway Check", "status": "NOT_RUN", "plain": "Awaiting Zero-Trust access decision.", "detail": ""},
            {"id": "infer", "icon": "⚡", "title": "Protected Inference", "status": "NOT_RUN", "plain": "Protected RAM++ execution locked until cleared.", "detail": ""},
        ]

    stage_by_id = {s.stage_id: s for s in (evaluation.stages if evaluation else [])}
    id_stg = stage_by_id.get("identity_provenance")
    safe_stg = stage_by_id.get("static_safety")
    int_stg = stage_by_id.get("artifact_integrity")
    ev_stg = stage_by_id.get("evidence_binding")
    gate_stg = stage_by_id.get("regression_atlas_gate")
    rt_stg = stage_by_id.get("red_team_and_masking")

    # Stage 3 combines Static Safety + File Integrity in plain terms
    if safe_stg and int_stg:
        art_status = (
            "FAIL" if ("FAIL" in (safe_stg.status, int_stg.status))
            else "WARN" if ("WARN" in (safe_stg.status, int_stg.status))
            else "PASS"
        )
        art_plain = (
            "File integrity verified · No unsafe opcodes"
            if art_status == "PASS"
            else (int_stg.detail if int_stg.status == "FAIL" else safe_stg.detail)
        )
        art_detail = f"Static Safety: {safe_stg.detail} | Disk Integrity: {int_stg.detail}"
    else:
        art_status, art_plain, art_detail = "NOT_RUN", "Artifact not inspected.", ""

    # Stage 4 combines Evidence Binding + Regression/ATLAS + Red-Team/Masking
    ev_statuses = [s.status for s in (ev_stg, gate_stg, rt_stg) if s is not None]
    if "FAIL" in ev_statuses:
        ev_status = "FAIL"
        failing = [s.detail for s in (ev_stg, gate_stg, rt_stg) if s and s.status == "FAIL"]
        ev_plain = failing[0] if failing else "Required security evidence failed or missing."
    elif "WARN" in ev_statuses:
        ev_status = "WARN"
        ev_plain = gate_stg.detail if gate_stg else "Security evidence passed with warning."
    elif "PASS" in ev_statuses:
        ev_status = "PASS"
        ev_plain = "Security tests & MITRE ATLAS evidence verified."
    else:
        ev_status = "NOT_RUN"
        ev_plain = "No security evidence bound yet."
    ev_detail = " | ".join(f"{s.label}: {s.status} — {s.detail}" for s in (ev_stg, gate_stg, rt_stg) if s)

    # Stage 5: Passport
    if passport is None:
        pass_status = "FAIL" if model.status in ("QUARANTINED", "REJECTED") else "NOT_RUN"
        pass_plain = "No active Security Passport issued."
        pass_detail = "Issue a Security Passport once all verification checkpoints pass."
    elif passport.status == PassportStatus.ACTIVE.value and model.status == ModelStatus.APPROVED.value:
        pass_status = "PASS"
        pass_plain = f"Credential {passport.passport_id} active."
        pass_detail = f"Issued {passport.issued_at[:19]}Z · Expires {passport.expires_at[:19]}Z"
    else:
        pass_status = "FAIL"
        pass_plain = f"Passport {passport.status}"
        pass_detail = passport.revocation_reason or f"Passport status is {passport.status}."

    # Stage 6 & 7: Gateway & Protected Inference
    if decision is None:
        gw_status = "NOT_RUN"
        gw_plain = "Awaiting gateway evaluation."
        gw_detail = ""
        inf_status = "NOT_RUN"
        inf_plain = "Protected inference locked until gateway admits."
    elif decision.allowed:
        gw_status = "ADMIT"
        gw_plain = "Gateway OPEN — Access permitted."
        gw_detail = decision.reason
        inf_status = "PASS"
        inf_plain = "Authorized for protected RAM++ inference."
    else:
        gw_status = decision.verdict  # DENY or QUARANTINE
        gw_plain = f"Gateway LOCKED ({decision.verdict})."
        gw_detail = decision.reason
        inf_status = "FAIL"
        inf_plain = "Blocked from inference execution."

    return [
        {
            "id": "arrive",
            "icon": "📦",
            "title": "Model Arrives",
            "status": "PASS",
            "plain": f"{model.name} v{model.version} ({model.deployment_tier})",
            "detail": f"Model ID: {model.model_id} · Path: {model.checkpoint_path}",
        },
        {
            "id": "identity",
            "icon": "🪪",
            "title": "Identity Verified",
            "status": id_stg.status if id_stg else "NOT_RUN",
            "plain": "Origin & provenance verified" if (id_stg and id_stg.status == "PASS") else (id_stg.detail if id_stg else "Pending"),
            "detail": id_stg.detail if id_stg else "",
        },
        {
            "id": "inspect",
            "icon": "🔬",
            "title": "Artifact Inspected",
            "status": art_status,
            "plain": art_plain,
            "detail": art_detail,
        },
        {
            "id": "evidence",
            "icon": "🧬",
            "title": "Evidence Reviewed",
            "status": ev_status,
            "plain": ev_plain,
            "detail": ev_detail,
        },
        {
            "id": "passport",
            "icon": "🛡️",
            "title": "Passport Issued",
            "status": pass_status,
            "plain": pass_plain,
            "detail": pass_detail,
        },
        {
            "id": "gateway",
            "icon": "🚧",
            "title": "Gateway Decision",
            "status": gw_status,
            "plain": gw_plain,
            "detail": gw_detail,
        },
        {
            "id": "infer",
            "icon": "⚡",
            "title": "Protected Inference",
            "status": inf_status,
            "plain": inf_plain,
            "detail": f"Environment: {model.deployment_tier} · Architecture: {model.architecture}",
        },
    ]


def render_clearance_journey(
    stages: List[Dict[str, Any]],
    *,
    key_prefix: str = "cc_stage",
) -> Dict[str, Any]:
    """Render the interactive 7-stage visual pipeline and return the currently selected stage."""
    selected_key = f"{key_prefix}_selected"
    sig_key = f"{key_prefix}_sig"
    state_sig = "|".join(f"{s['id']}:{s['status']}" for s in stages)
    if selected_key not in st.session_state or st.session_state.get(sig_key) != state_sig:
        first_issue = next(
            (s["id"] for s in stages if s["status"] in ("FAIL", "DENY", "QUARANTINE", "NOT_RUN")),
            "gateway",
        )
        st.session_state[selected_key] = first_issue
        st.session_state[sig_key] = state_sig

    active_id = st.session_state[selected_key]

    # Connected SVG directional progress track above nodes
    svg_nodes = []
    for i, stg in enumerate(stages):
        cx = 50 + i * 140
        col = _tone(stg["status"])
        if i < len(stages) - 1:
            next_col = _tone(stages[i + 1]["status"])
            line_col = col if stg["status"] in ("PASS", "ADMIT", "WARN") else P["border_hi"]
            svg_nodes.append(
                f"<line x1='{cx + 18}' y1='18' x2='{cx + 122}' y2='18' stroke='{line_col}' stroke-width='2.5' stroke-dasharray='{'4,3' if stg['status']=='NOT_RUN' else 'none'}'/>"
                f"<polygon points='{cx + 122},14 {cx + 130},18 {cx + 122},22' fill='{next_col}'/>"
            )
        ring_fill = col if stg["id"] == active_id else P["panel"]
        text_fill = P["bg"] if stg["id"] == active_id else col
        svg_nodes.append(
            f"<circle cx='{cx}' cy='18' r='13' fill='{ring_fill}' stroke='{col}' stroke-width='2'/>"
            f"<text x='{cx}' y='22' text-anchor='middle' fill='{text_fill}' font-family='IBM Plex Mono, monospace' font-size='10' font-weight='700'>0{i+1}</text>"
        )

    cards_html = []
    for i, stg in enumerate(stages):
        col = _tone(stg["status"])
        sel_cls = "selected" if stg["id"] == active_id else ""
        pill_bg = f"rgba(70,196,111,0.14)" if col == P["green"] else (
            "rgba(255,92,92,0.14)" if col == P["red"] else (
                "rgba(232,163,61,0.14)" if col == P["amber"] else "rgba(131,148,161,0.14)"
            )
        )
        cards_html.append(
            f"<div class='cc-node {sel_cls}' style='border-top:3px solid {col};'>"
            f"<div class='cc-node-step'>Step 0{i+1}</div>"
            f"<div class='cc-node-icon'>{stg['icon']}</div>"
            f"<div class='cc-node-title'>{html.escape(stg['title'])}</div>"
            f"<span class='cc-pill' style='background:{pill_bg};color:{col};border:1px solid {col};'>{html.escape(stg['status'])}</span>"
            f"</div>"
        )

    _render_html(
        f"""
        <div class="cc-journey-wrap">
            <svg viewBox="0 0 940 36" width="100%" height="36" style="display:block;margin-bottom:6px;">
                {''.join(svg_nodes)}
            </svg>
            <div class="cc-journey-grid">{''.join(cards_html)}</div>
        </div>
        """
    )

    cols = st.columns(len(stages))
    for col_widget, stg in zip(cols, stages):
        with col_widget:
            if st.button(
                f"Inspect 0{stages.index(stg)+1}",
                key=f"{key_prefix}_btn_{stg['id']}",
                use_container_width=True,
                type="primary" if stg["id"] == active_id else "secondary",
            ):
                st.session_state[selected_key] = stg["id"]
                st.rerun()

    chosen = next((s for s in stages if s["id"] == st.session_state[selected_key]), stages[0])
    c_tone = _tone(chosen["status"])
    _render_html(
        f"""
        <div class="cc-spotlight" style="border-left-color:{c_tone};">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-weight:600;color:{P['text_hi']};">{chosen['icon']} {html.escape(chosen['title'])}</span>
                <span class="cc-pill" style="color:{c_tone};border:1px solid {c_tone};">{html.escape(chosen['status'])}</span>
            </div>
            <div style="margin-top:5px;color:{P['text']};font-size:12.5px;">{html.escape(chosen['plain'])}</div>
        </div>
        """
    )
    if chosen.get("detail"):
        with st.expander("Technical verification details", expanded=False):
            st.code(chosen["detail"], language="text")
    return chosen


def render_digital_passport_credential(
    model: Optional[ModelRecord],
    passport: Optional[SecurityPassport],
    *,
    signature_valid: Optional[bool] = None,
    verify_reason: str = "",
) -> None:
    """Render an interactive digital security credential card with plain-language status."""
    if model is None:
        st.info("No model selected. Register a checkpoint or launch a Clearance Challenge mission.")
        return

    if passport is None:
        status_label = "QUARANTINED" if model.status == ModelStatus.QUARANTINED.value else "UNVERIFIED"
        col = _tone(status_label)
        _render_html(
            f"""
            <div class="cc-cred" style="border-left:4px solid {col};">
                <div class="cc-cred-top">
                    <div>
                        <div class="cc-k">AI Model Security Credential</div>
                        <div style="font-size:16px;font-weight:600;color:{P['text_hi']};">{html.escape(model.name)} · v{html.escape(model.version)}</div>
                    </div>
                    <span class="cc-cred-seal" style="color:{col};border:1px solid {col};background:rgba(255,92,92,0.10);">{html.escape(status_label)}</span>
                </div>
                <div class="cc-cred-row">
                    <div><div class="cc-k">Fingerprint (Short)</div><div class="cc-v">{html.escape(model.sha256[:12])}…{html.escape(model.sha256[-6:])}</div></div>
                    <div><div class="cc-k">Clearance Status</div><div class="cc-v">{html.escape(model.quarantine_reason or 'No active Security Passport issued yet')}</div></div>
                </div>
            </div>
            """
        )
        return

    effective_status = "QUARANTINED" if model.status == ModelStatus.QUARANTINED.value else passport.status
    col = _tone(effective_status)
    seal_text = {
        "ACTIVE": "CLEARED · VERIFIED",
        "REVOKED": "REVOKED · BLOCKED",
        "EXPIRED": "EXPIRED · RENEW",
        "SUSPENDED": "SUSPENDED · POLICY",
        "QUARANTINED": "QUARANTINED · LOCKED",
    }.get(effective_status, effective_status)

    exp_dt = parse_iso_utc(passport.expires_at)
    iss_dt = parse_iso_utc(passport.issued_at)
    pct_remaining = 0.0
    ttl_label = "Expired"
    if exp_dt and iss_dt:
        now = datetime.now(timezone.utc)
        total_s = max((exp_dt - iss_dt).total_seconds(), 1.0)
        rem_s = max((exp_dt - now).total_seconds(), 0.0)
        pct_remaining = min(100.0, max(0.0, (rem_s / total_s) * 100.0))
        if effective_status == "REVOKED":
            pct_remaining = 0.0
            ttl_label = f"Revoked ({passport.revoked_at[:10] if passport.revoked_at else 'incident'})"
        elif rem_s > 0:
            ttl_label = f"{rem_s / 3600.0:.1f}h remaining"

    short_fp = f"{passport.checkpoint_sha256[:10]}…{passport.checkpoint_sha256[-6:]}"
    integrity_text = "File integrity verified" if signature_valid else "Verification blocked"

    _render_html(
        f"""
        <div class="cc-cred" style="border-left:4px solid {col};">
            <div class="cc-cred-top">
                <div style="display:flex;align-items:center;gap:10px;">
                    <svg width="34" height="34" viewBox="0 0 36 36">
                        <polygon points="18,2 32,9 32,20 18,34 4,20 4,9" fill="rgba(14,20,25,0.9)" stroke="{col}" stroke-width="2"/>
                        <text x="18" y="22" text-anchor="middle" fill="{col}" font-size="13" font-weight="700">{'✓' if effective_status=='ACTIVE' and signature_valid else '✕'}</text>
                    </svg>
                    <div>
                        <div class="cc-k">Digital Security Passport · {html.escape(passport.passport_id)}</div>
                        <div style="font-size:15px;font-weight:600;color:{P['text_hi']};">{html.escape(passport.model_name)} · v{html.escape(passport.model_version)}</div>
                    </div>
                </div>
                <span class="cc-cred-seal" style="color:{col};border:1px solid {col};background:rgba(14,20,25,0.65);">{html.escape(seal_text)}</span>
            </div>
            <div class="cc-cred-row">
                <div><div class="cc-k">Cryptographic Seal</div><div class="cc-v" style="color:{col};">{html.escape(integrity_text)}</div></div>
                <div><div class="cc-k">Fingerprint</div><div class="cc-v">{html.escape(short_fp)}</div></div>
                <div><div class="cc-k">Validity Window</div><div class="cc-v">{html.escape(ttl_label)}</div></div>
                <div><div class="cc-k">Evidence Bound</div><div class="cc-v">{len(passport.evidence_refs)} security module(s) · {len(passport.atlas_techniques)} ATLAS</div></div>
            </div>
            <div class="cc-bar-bg">
                <div style="width:{pct_remaining:.1f}%;height:100%;background:{col};"></div>
            </div>
        </div>
        """
    )

    with st.expander("Credential metadata, full hashes & signature", expanded=False):
        st.markdown(f"- **Verification:** {verify_reason}")
        st.markdown(f"- **Issued by:** `{passport.issued_by}` at `{passport.issued_at}`")
        st.markdown(f"- **Expires:** `{passport.expires_at}` (Renewals: `{passport.renewal_count}`)")
        if passport.revocation_reason:
            st.markdown(f"- **Revocation reason:** {passport.revocation_reason}")
        st.markdown(f"- **Full SHA-256:** `{passport.checkpoint_sha256}`")
        st.markdown(f"- **HMAC Signature Digest:** `{passport.signature_digest}`")
        st.caption(
            "Scope: Certifies artifact identity, static safety, and bound test evidence under active policy; "
            "does not certify robustness against unseen attacks."
        )


def _plain_english_reason(model: Optional[ModelRecord], decision: Optional[AdmissionDecision]) -> str:
    """Return a clear, plain-English explanation for why the gateway admitted or blocked the model."""
    if model is None or decision is None:
        return "Select or register a model checkpoint to evaluate gateway access."
    if decision.allowed:
        return f"All checks passed and Security Passport {decision.passport_id} is active. Protected inference is permitted."
    raw = decision.reason or ""
    if "no active Security Passport" in raw:
        return (
            "No Security Passport has been issued for this model yet. "
            "If Steps 01–04 passed, click 'Issue Passport' on the left to authorize protected inference."
        )
    if "REVOKED" in raw:
        return f"The Security Passport for this model was revoked and can no longer be used. ({raw})"
    if "QUARANTINED" in model.status or "integrity" in raw.lower() or "SHA-256" in raw:
        return f"File integrity check failed — the checkpoint may have been modified or quarantined. ({raw})"
    if "expired" in raw.lower():
        return "This model's Security Passport has expired and must be renewed or reissued."
    if "policy" in raw.lower() or "evidence" in raw.lower():
        return f"Security policy requirements are not satisfied. ({raw})"
    return raw


def render_live_gateway_diagram(
    model: Optional[ModelRecord],
    decision: Optional[AdmissionDecision],
) -> None:
    """Visualize the model approaching the Admission Gateway and either entering or being blocked."""
    if model is None or decision is None:
        col = P["muted"]
        gate_label = "IDLE · NO MODEL"
        reason_text = _plain_english_reason(model, decision)
        allowed = False
    elif decision.allowed:
        col = P["green"]
        gate_label = "GATE OPEN · ADMIT"
        reason_text = _plain_english_reason(model, decision)
        allowed = True
    else:
        col = P["red"]
        gate_label = f"GATE LOCKED · {decision.verdict}"
        reason_text = _plain_english_reason(model, decision)
        allowed = False

    model_lbl = html.escape(f"{model.name} v{model.version}" if model else "No Model")
    right_fill = "rgba(70,196,111,0.10)" if allowed else "rgba(255,92,92,0.06)"
    right_border = P["green"] if allowed else P["border"]
    right_text = "SERVING PROTECTED INFERENCE" if allowed else "DESTINATION ISOLATED"
    path_2_color = P["green"] if allowed else P["red"]
    path_2_dash = "none" if allowed else "5,4"
    barrier = (
        f"<circle cx='350' cy='58' r='24' fill='rgba(70,196,111,0.14)' stroke='{P['green']}' stroke-width='2.5'/>"
        f"<text x='350' y='63' text-anchor='middle' fill='{P['green']}' font-size='18' font-weight='700'>✓</text>"
        if allowed
        else f"<rect x='332' y='34' width='36' height='48' rx='4' fill='rgba(255,92,92,0.16)' stroke='{P['red']}' stroke-width='2.5'/>"
             f"<text x='350' y='63' text-anchor='middle' fill='{P['red']}' font-size='18' font-weight='700'>✕</text>"
    )

    _render_html(
        f"""
        <div style="background:{P['panel']};border:1px solid {P['border']};border-radius:3px;padding:12px 14px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span class="cc-k">Live Admission Gateway Enforcement</span>
                <span class="cc-pill" style="color:{col};border:1px solid {col};">{html.escape(gate_label)}</span>
            </div>
            <svg viewBox="0 0 700 116" width="100%" height="116" style="display:block;">
                <rect x="12" y="26" width="190" height="64" rx="4" fill="{P['bg_alt']}" stroke="{P['cyan']}" stroke-width="1.5"/>
                <text x="107" y="49" text-anchor="middle" fill="{P['muted']}" font-family="IBM Plex Mono, monospace" font-size="9">INCOMING ARTIFACT</text>
                <text x="107" y="69" text-anchor="middle" fill="{P['text_hi']}" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600">{model_lbl[:24]}</text>
                <line x1="202" y1="58" x2="316" y2="58" stroke="{P['cyan']}" stroke-width="2.5"/>
                <polygon points="316,53 326,58 316,63" fill="{P['cyan']}"/>
                {barrier}
                <text x="350" y="102" text-anchor="middle" fill="{col}" font-family="IBM Plex Mono, monospace" font-size="9.5" font-weight="600">{html.escape(gate_label)}</text>
                <line x1="378" y1="58" x2="486" y2="58" stroke="{path_2_color}" stroke-width="2.5" stroke-dasharray="{path_2_dash}"/>
                <polygon points="486,53 496,58 486,63" fill="{path_2_color}"/>
                <rect x="498" y="26" width="190" height="64" rx="4" fill="{right_fill}" stroke="{right_border}" stroke-width="1.5"/>
                <text x="593" y="49" text-anchor="middle" fill="{P['muted']}" font-family="IBM Plex Mono, monospace" font-size="9">RAM++ ENDPOINT</text>
                <text x="593" y="69" text-anchor="middle" fill="{P['text_hi'] if allowed else P['muted']}" font-family="IBM Plex Sans, sans-serif" font-size="10.5" font-weight="600">{right_text}</text>
            </svg>
            <div style="margin-top:8px;padding:9px 12px;background:{P['bg_alt']};border-left:4px solid {col};font-size:12.5px;color:{P['text_hi']};">
                <b>{'Access Granted:' if allowed else 'Why Access Is Blocked:'}</b> {html.escape(reason_text)}
            </div>
        </div>
        """
    )


def render_evidence_network(
    model: ModelRecord,
    evidence_list: List[SecurityEvidenceRecord],
    policy: AdmissionPolicy,
    *,
    key_prefix: str = "ev_net",
) -> None:
    """Interactive node-based Security Evidence Network connecting the model to all security modules."""
    model_all = [e for e in evidence_list if e.model_id == model.model_id]
    matching = [
        e for e in model_all
        if e.checkpoint_sha256.lower() == model.sha256.lower() and e.model_version == model.version
    ]
    now = datetime.now(timezone.utc)

    def _classify_module(mod_names: Tuple[str, ...], required: bool, label: str, desc: str) -> Dict[str, Any]:
        recs = [e for e in matching if e.source_module in mod_names]
        if not recs:
            unmatched = [e for e in model_all if e.source_module in mod_names]
            if unmatched:
                rec = unmatched[0]
                if not rec.checkpoint_sha256:
                    return {"label": label, "state": "INCONCLUSIVE", "color": P["amber"], "summary": rec.summary, "record": rec, "desc": desc}
                return {"label": label, "state": "HASH_MISMATCH", "color": P["red"], "summary": rec.summary, "record": rec, "desc": desc}
            return {
                "label": label,
                "state": "MISSING" if required else "OPTIONAL",
                "color": P["red"] if required else P["muted"],
                "summary": "Required evidence is missing." if required else "Optional check not yet attached.",
                "record": None,
                "desc": desc,
            }
        rec = recs[0]
        gen = parse_iso_utc(rec.generated_at)
        stale = bool(gen and ((now - gen).total_seconds() / 3600.0 > policy.max_evidence_age_hours))
        if stale:
            return {"label": label, "state": "STALE", "color": P["amber"], "summary": f"Stale evidence ({rec.summary})", "record": rec, "desc": desc}
        st_u = rec.status.upper()
        if st_u == "PASS":
            return {"label": label, "state": "VERIFIED", "color": P["green"], "summary": rec.summary, "record": rec, "desc": desc}
        if st_u == "WARN":
            return {"label": label, "state": "WARNING", "color": P["amber"], "summary": rec.summary, "record": rec, "desc": desc}
        if st_u == "INCONCLUSIVE":
            return {"label": label, "state": "INCONCLUSIVE", "color": P["amber"], "summary": rec.summary, "record": rec, "desc": desc}
        if st_u == "NOT_RUN":
            return {"label": label, "state": "OPTIONAL", "color": P["muted"], "summary": rec.summary, "record": rec, "desc": desc}
        return {"label": label, "state": "FAILED", "color": P["red"], "summary": rec.summary, "record": rec, "desc": desc}

    # Build ATLAS node from matching evidence
    atlas_items: List[Dict[str, Any]] = []
    for rec in matching:
        atlas_items.extend([m for m in rec.atlas_mappings if isinstance(m, dict)])
    atlas_state = (
        "VERIFIED" if atlas_items
        else ("MISSING" if policy.require_atlas_coverage else "OPTIONAL")
    )
    atlas_node = {
        "label": "MITRE ATLAS",
        "state": atlas_state,
        "color": _tone("PASS" if atlas_items else ("MISSING" if policy.require_atlas_coverage else "OPTIONAL")),
        "summary": f"{len({m.get('technique_id') for m in atlas_items if m.get('technique_id')})} ATLAS technique(s) mapped." if atlas_items else "No ATLAS mappings bound.",
        "record": None,
        "atlas_items": atlas_items,
        "desc": "Maps adversarial & supply-chain checks to MITRE ATLAS techniques.",
    }

    nodes = {
        "Integrity": _classify_module(("static_safety",), policy.require_static_safety_pass, "Integrity & Safety", "Static pickle/container safety and SHA-256 fingerprint."),
        "Regression": _classify_module(("ci_gate", "regression_gate"), policy.require_regression_or_ci_evidence, "Regression / CI Gate", "Clean & adversarial tag retention regression gate."),
        "ATLAS": atlas_node,
        "Masking": _classify_module(("gradient_masking",), not policy.allow_gradient_masking_not_run, "Gradient Masking", "Checks for obfuscated or zeroed input gradients."),
        "RedTeam": _classify_module(("red_team_orchestrator",), policy.require_red_team_evidence, "Red-Team Orchestrator", "Adaptive FGSM/PGD mission findings."),
    }

    # Plotly radial network diagram
    coords = {
        "Model": (0.0, 0.0),
        "Integrity": (-1.35, 0.75),
        "Regression": (0.0, 1.15),
        "ATLAS": (1.35, 0.75),
        "Masking": (-1.05, -0.95),
        "RedTeam": (1.05, -0.95),
    }
    fig = go.Figure()
    mx, my = coords["Model"]
    for key, info in nodes.items():
        nx, ny = coords[key]
        fig.add_trace(
            go.Scatter(
                x=[mx, nx],
                y=[my, ny],
                mode="lines",
                line=dict(
                    color=info["color"],
                    width=2.2,
                    dash="dot" if info["state"] in ("OPTIONAL", "STALE") else "solid",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Center Model node
    model_col = _tone(model.status)
    fig.add_trace(
        go.Scatter(
            x=[mx],
            y=[my],
            mode="markers+text",
            marker=dict(size=42, color=P["panel_hi"], line=dict(width=3, color=model_col)),
            text=[f"{model.name[:14]}<br>v{model.version}"],
            textposition="bottom center",
            textfont=dict(family=MONO_STACK, size=10, color=P["text_hi"]),
            hovertext=f"Model: {model.name} v{model.version} ({model.status})",
            hoverinfo="text",
            showlegend=False,
        )
    )

    for key, info in nodes.items():
        nx, ny = coords[key]
        fig.add_trace(
            go.Scatter(
                x=[nx],
                y=[ny],
                mode="markers+text",
                marker=dict(size=30, color=P["panel"], line=dict(width=3, color=info["color"])),
                text=[f"{info['label']}<br>[{info['state']}]"],
                textposition="top center" if ny >= 0 else "bottom center",
                textfont=dict(family=MONO_STACK, size=9.5, color=info["color"]),
                hovertext=f"{info['label']} ({info['state']}): {info['summary']}",
                hoverinfo="text",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Security Evidence Network (Real Hash-Bound Records)",
        xaxis=dict(visible=False, range=[-2.0, 2.0]),
        yaxis=dict(visible=False, range=[-1.55, 1.65]),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    render_plotly(fig, height=320)

    selected_node = st.radio(
        "Inspect Evidence Node",
        list(nodes.keys()),
        format_func=lambda k: f"{nodes[k]['label']} ({nodes[k]['state']})",
        horizontal=True,
        key=f"{key_prefix}_node_sel",
    )
    chosen = nodes[selected_node]
    st.markdown(
        f"**{chosen['label']}** — {chosen['summary']}  \n"
        f"<span style='color:{P['muted']};font-size:11.5px;'>{html.escape(chosen['desc'])}</span>",
        unsafe_allow_html=True,
    )
    if chosen.get("atlas_items"):
        df = pd.DataFrame([
            {
                "Technique": f"{m.get('technique_id', '')} · {m.get('technique_name', '')}",
                "Status": m.get("status", "NOT_RUN"),
                "Role": m.get("role", ""),
            }
            for m in chosen["atlas_items"]
        ]).drop_duplicates()
        st.dataframe(df, use_container_width=True, hide_index=True)
    elif chosen.get("record") is not None:
        rec = chosen["record"]
        with st.expander("Detailed evidence metrics & configuration", expanded=False):
            st.json({"evidence_id": rec.evidence_id, "metrics": rec.metrics, "config": rec.evaluation_config})


def render_artifact_integrity_inspector(
    model: ModelRecord,
    live_integrity: Tuple[bool, str, Dict[str, Any]],
) -> None:
    """Graphical Artifact Integrity Inspector with raw JSON tucked inside an expander."""
    ok_int, int_msg, details = live_integrity
    safety = details.get("static_safety") or model.static_safety or {}
    expected_sha = str(details.get("expected_sha256") or model.sha256 or "")
    actual_sha = str(details.get("actual_sha256") or "")
    hash_match = bool(actual_sha and actual_sha.lower() == expected_sha.lower())

    col = P["green"] if (ok_int and hash_match) else P["red"]
    headline = "File integrity verified" if (ok_int and hash_match) else "Artifact modification or safety anomaly detected"
    ops = int(safety.get("pickle_ops_scanned", 0))
    blocked = list(safety.get("blocked_globals", []))
    size_mb = (model.file_size_bytes or 0) / (1024 * 1024)

    _render_html(
        f"""
        <div style="background:{P['panel']};border:1px solid {P['border']};border-left:4px solid {col};border-radius:3px;padding:14px 16px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <span style="font-size:14px;font-weight:600;color:{P['text_hi']};">🔬 {html.escape(headline)}</span>
                <span class="cc-pill" style="color:{col};border:1px solid {col};">{'MATCH' if hash_match else 'MISMATCH'}</span>
            </div>
            <div class="cc-cred-row">
                <div><div class="cc-k">Registered Fingerprint</div><div class="cc-v">{html.escape(expected_sha[:14])}…{html.escape(expected_sha[-8:])}</div></div>
                <div><div class="cc-k">Live Disk Fingerprint</div><div class="cc-v" style="color:{col};">{html.escape((actual_sha[:14] + '…' + actual_sha[-8:]) if actual_sha else 'MISSING ON DISK')}</div></div>
                <div><div class="cc-k">Static Opcode Scan</div><div class="cc-v">{ops:,} opcodes · {len(blocked)} blocked global(s)</div></div>
                <div><div class="cc-k">Artifact Format & Size</div><div class="cc-v">{html.escape(str(safety.get('format_type', 'unknown')))} · {size_mb:.2f} MB</div></div>
            </div>
            <div style="margin-top:8px;font-size:12px;color:{P['text_2']};">{html.escape(int_msg)}</div>
        </div>
        """
    )
    if blocked or safety.get("errors"):
        st.error("Detected anomalies: " + "; ".join(safety.get("errors") or blocked))
    with st.expander("Advanced Evidence (Full SHA-256 & Static Scan JSON)", expanded=False):
        st.json({"expected_sha256": expected_sha, "actual_sha256": actual_sha, "static_safety": safety})


def render_passport_lifecycle_diagram(
    model: ModelRecord,
    events: List[SecurityEvent],
) -> None:
    """Interactive SVG state diagram showing current model/passport state and real recorded transitions."""
    state = model.status
    nodes = [
        ("REGISTERED", 80, 70, "Registered"),
        ("APPROVED", 250, 70, "Approved / Active"),
        ("QUARANTINED", 430, 30, "Quarantined"),
        ("REVOKED", 430, 110, "Revoked"),
        ("EXPIRED", 250, 130, "Expired"),
    ]
    edges = [
        (125, 70, 195, 70),
        (305, 62, 380, 34),
        (305, 78, 380, 108),
        (250, 92, 250, 112),
        (380, 38, 125, 64),
    ]
    svg_parts = []
    for x1, y1, x2, y2 in edges:
        svg_parts.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{P['border_hi']}' stroke-width='1.8'/>")
    for key, cx, cy, lbl in nodes:
        active = state == key
        col = _tone(key) if active else P["border_hi"]
        fill = P["panel_hi"] if active else P["bg_alt"]
        sw = "2.5" if active else "1.2"
        svg_parts.append(
            f"<rect x='{cx - 58}' y='{cy - 18}' width='116' height='36' rx='4' fill='{fill}' stroke='{col}' stroke-width='{sw}'/>"
            f"<text x='{cx}' y='{cy + 4}' text-anchor='middle' fill='{P['text_hi'] if active else P['muted']}' font-family='IBM Plex Mono, monospace' font-size='9.5' font-weight='{'700' if active else '500'}'>{html.escape(lbl)}</text>"
        )

    model_events = [e for e in events if e.model_id == model.model_id][:5]
    trans_html = "".join(
        f"<li><code>{html.escape(e.timestamp[:19])}Z</code> · <b>{html.escape(e.event_type)}</b> — {html.escape(e.reason)}</li>"
        for e in model_events
    ) or "<li>No lifecycle transitions recorded yet.</li>"

    _render_html(
        f"""
        <div style="background:{P['panel']};border:1px solid {P['border']};border-radius:3px;padding:12px 14px;">
            <div class="cc-k" style="margin-bottom:6px;">Passport Lifecycle State Machine (Current: {html.escape(state)})</div>
            <svg viewBox="0 0 520 155" width="100%" height="155" style="display:block;">
                {''.join(svg_parts)}
            </svg>
            <ul style="margin:6px 0 0 16px;padding:0;font-size:11.5px;color:{P['text_2']};">{trans_html}</ul>
        </div>
        """
    )


def render_security_analytics(
    *,
    models: List[ModelRecord],
    passports: List[SecurityPassport],
    evidence_list: List[SecurityEvidenceRecord],
    events: List[SecurityEvent],
    evaluation: Optional[PolicyEvaluationResult],
    selected_model: Optional[ModelRecord],
    policy: AdmissionPolicy,
) -> None:
    """Render analytical graphs strictly from real persisted backend data (honest empty states)."""
    c1, c2 = st.columns(2)

    # 1. Checkpoint Outcome Breakdown
    with c1:
        if evaluation and evaluation.stages:
            counts: Dict[str, int] = {}
            for s in evaluation.stages:
                counts[s.status] = counts.get(s.status, 0) + 1
            fig = go.Figure(
                go.Bar(
                    x=list(counts.keys()),
                    y=list(counts.values()),
                    marker_color=[_tone(k) for k in counts.keys()],
                )
            )
            fig.update_layout(title="Security Checkpoint Outcomes (Selected Model)")
            render_plotly(fig, height=230)
        else:
            st.info("Checkpoint outcome chart requires a selected model evaluation.")

    # 2. Evidence Coverage & Freshness
    with c2:
        now = datetime.now(timezone.utc)
        target_ev = [
            e for e in evidence_list
            if selected_model is None or e.model_id == selected_model.model_id
        ]
        if target_ev:
            labels, ages, colors = [], [], []
            for e in target_ev[:10]:
                dt = parse_iso_utc(e.generated_at)
                age_h = round((now - dt).total_seconds() / 3600.0, 2) if dt else 0.0
                labels.append(f"{e.source_module} ({e.evidence_id[-6:]})")
                ages.append(age_h)
                colors.append(P["amber"] if age_h > policy.max_evidence_age_hours else _tone(e.status))
            fig = go.Figure(go.Bar(x=labels, y=ages, marker_color=colors, name="Age (hours)"))
            fig.add_hline(y=policy.max_evidence_age_hours, line_dash="dash", line_color=P["red"], annotation_text="Max Age Limit")
            fig.update_layout(title="Evidence Age vs Freshness Policy (Hours)")
            render_plotly(fig, height=230)
        else:
            st.info("No bound evidence records available to plot freshness.")

    c3, c4 = st.columns(2)

    # 3. Admission Approval vs Rejection Distribution
    with c3:
        admit_cnt = sum(1 for e in events if e.event_type == "ADMISSION_ALLOWED")
        deny_cnt = sum(1 for e in events if e.event_type == "ADMISSION_DENIED" and e.verdict != "QUARANTINE")
        quar_cnt = sum(1 for e in events if e.verdict == "QUARANTINE")
        if admit_cnt + deny_cnt + quar_cnt > 0:
            fig = go.Figure(
                go.Bar(
                    x=["ADMIT", "DENY", "QUARANTINE"],
                    y=[admit_cnt, deny_cnt, quar_cnt],
                    marker_color=[P["green"], P["amber"], P["red"]],
                )
            )
            fig.update_layout(title="Admission Decisions Distribution")
            render_plotly(fig, height=230)
        else:
            st.info("No admission decisions recorded in audit log yet.")

    # 4. Model Registry & Passport Status Distribution
    with c4:
        if models or passports:
            reg_counts: Dict[str, int] = {}
            for m in models:
                reg_counts[f"Model:{m.status}"] = reg_counts.get(f"Model:{m.status}", 0) + 1
            for p in passports:
                reg_counts[f"Passport:{p.status}"] = reg_counts.get(f"Passport:{p.status}", 0) + 1
            fig = go.Figure(
                go.Bar(
                    x=list(reg_counts.keys()),
                    y=list(reg_counts.values()),
                    marker_color=[_tone(k.split(":", 1)[1]) for k in reg_counts.keys()],
                )
            )
            fig.update_layout(title="Registry & Passport Status Distribution")
            render_plotly(fig, height=230)
        else:
            st.info("Registry and passport status distribution is empty.")

    # 5. Policy Threshold Comparison (only when real measurements exist!)
    c5, c6 = st.columns(2)
    with c5:
        measured_pairs: List[Tuple[str, float, float]] = []
        if selected_model:
            gate_evs = [
                e for e in evidence_list
                if e.model_id == selected_model.model_id
                and e.checkpoint_sha256.lower() == selected_model.sha256.lower()
                and e.source_module in ("ci_gate", "regression_gate")
            ]
            if gate_evs:
                m_dict = gate_evs[0].metrics
                if isinstance(m_dict.get("fgsm_retention"), (int, float)):
                    measured_pairs.append(("FGSM Retention (%)", float(m_dict["fgsm_retention"]), float(policy.min_fgsm_tag_retention)))
                if isinstance(m_dict.get("semantic_consistency"), (int, float)):
                    measured_pairs.append(("PGD Semantic (%)", float(m_dict["semantic_consistency"]), float(policy.min_pgd_semantic_consistency)))
        if measured_pairs:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Measured", x=[x[0] for x in measured_pairs], y=[x[1] for x in measured_pairs], marker_color=P["cyan"]))
            fig.add_trace(go.Bar(name="Policy Minimum", x=[x[0] for x in measured_pairs], y=[x[2] for x in measured_pairs], marker_color=P["amber"]))
            fig.update_layout(barmode="group", title="Measured Security Metrics vs Policy Thresholds")
            render_plotly(fig, height=230)
        else:
            st.info("No numeric regression metrics bound for selected model to compare against policy thresholds.")

    # 6. Security Event Timeline
    with c6:
        if events:
            ordered = list(reversed(events[:40]))
            fig = go.Figure(
                go.Scatter(
                    x=[e.timestamp[:19] for e in ordered],
                    y=[e.event_type for e in ordered],
                    mode="markers",
                    marker=dict(
                        size=10,
                        color=[_tone(e.verdict or ("FAIL" if e.severity in ("HIGH", "CRITICAL") else "PASS")) for e in ordered],
                    ),
                    text=[f"{e.event_type}: {e.reason}" for e in ordered],
                    hoverinfo="text",
                )
            )
            fig.update_layout(title="Security Event Timeline (Recent Persisted Events)")
            render_plotly(fig, height=230)
        else:
            st.info("Security event timeline will populate as operations are logged.")
