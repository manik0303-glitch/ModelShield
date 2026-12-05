"""AI Model Security Clearance Center — interactive Blue Team Passport & Admission Gateway UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st
from PIL import Image

from blue_team.auth import AuthorizationError, Role
from blue_team.challenge import MISSIONS, SecurityClearanceChallenge
from blue_team.demo import _test_inference_fn, register_workspace_rampp_baseline
from blue_team.enforcement import get_gateway
from blue_team.gateway import AdmissionDeniedError, AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionDecision, AdmissionPolicy, ModelRecord, ModelStatus
from blue_team.visuals import (
    build_journey_stages,
    inject_clearance_css,
    render_artifact_integrity_inspector,
    render_clearance_journey,
    render_digital_passport_credential,
    render_evidence_network,
    render_live_gateway_diagram,
    render_passport_lifecycle_diagram,
    render_security_analytics,
)
from config import get_ram_plus_paths
from ui import workspace_kit as kit
from ui.theme import render_table, workspace_header

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_ROLE_LABELS = {
    "Security Officer (Full Authority)": Role.SECURITY_OFFICER,
    "ML Operator (Register / Bind Evidence)": Role.OPERATOR,
    "Auditor / Viewer (Read-Only)": Role.VIEWER,
}


def _issue_session_token(gateway: AdmissionGateway, role_label: str) -> str:
    role = _ROLE_LABELS[role_label]
    subject = {
        Role.SECURITY_OFFICER: "blue_team_officer",
        Role.OPERATOR: "ml_operator_01",
        Role.VIEWER: "soc_viewer",
    }[role]
    return gateway.authority.issue_token(subject=subject, role=role)


def _render_clearance_challenge() -> None:
    """Interactive 5-mission flagship Security Clearance Challenge."""
    challenge = SecurityClearanceChallenge()
    if "bt_challenge_mission" not in st.session_state:
        st.session_state["bt_challenge_mission"] = MISSIONS[0]["id"]

    # Mission progress header (strictly earned from real backend completion)
    mission_states = {m["id"]: challenge.get_mission_state(m["id"]) for m in MISSIONS}
    cleared_count = sum(1 for s in mission_states.values() if s.get("completed"))

    h1, h2 = st.columns([4, 1])
    with h1:
        st.progress(cleared_count / len(MISSIONS), text=f"Security Clearance Progress: {cleared_count} / {len(MISSIONS)} missions verified")
    with h2:
        if st.button("Reset Challenge", key="chal_reset_all", use_container_width=True):
            challenge.reset_all()
            st.rerun()

    # Selectable mission cards
    m_cols = st.columns(len(MISSIONS))
    active_mid = st.session_state["bt_challenge_mission"]
    for col, mission in zip(m_cols, MISSIONS):
        st_m = mission_states[mission["id"]]
        badge = "✅" if st_m.get("completed") else "▶"
        with col:
            if st.button(
                f"{badge} {mission['code']}: {mission['title']}",
                key=f"chal_sel_{mission['id']}",
                type="primary" if mission["id"] == active_mid else "secondary",
                use_container_width=True,
            ):
                st.session_state["bt_challenge_mission"] = mission["id"]
                st.rerun()

    mission = next(m for m in MISSIONS if m["id"] == st.session_state["bt_challenge_mission"])
    m_state = mission_states[mission["id"]]

    # Mission briefing strip
    with st.container(border=True):
        b1, b2, b3 = st.columns([2, 2, 1])
        with b1:
            st.markdown(f"**{mission['code']} · {mission['title']}**")
            st.caption(mission["objective"])
        with b2:
            st.markdown("**Starting State**")
            st.caption(f"{mission['starting_state']} ({mission['threat_context']})")
        with b3:
            inf_state = m_state.get("inference_status", "NOT_STARTED")
            st.metric("Protected Inference", inf_state)

        # Interactive step buttons
        step_cols = st.columns(len(mission["steps"]))
        completed_steps = set(m_state.get("completed_steps", []))
        for sc, step in zip(step_cols, mission["steps"]):
            done = step["id"] in completed_steps
            with sc:
                if st.button(
                    f"{'✓ ' if done else ''}{step['label']}",
                    key=f"chal_step_{mission['id']}_{step['id']}",
                    type="primary" if not done else "secondary",
                    use_container_width=True,
                ):
                    try:
                        challenge.execute_step(mission["id"], step["id"])
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Operation failed: {exc}")

    # Live backend state visualization for the active mission model
    model_id = m_state.get("model_id")
    model = challenge.store.get_model(model_id) if model_id else None
    passport = (
        challenge.store.get_passport(model.active_passport_id)
        if (model and model.active_passport_id)
        else None
    )
    evaluation = (
        challenge.gateway.evaluate_policy(model.model_id, policy_id="challenge-zero-trust", verify_disk_integrity=False)
        if model
        else None
    )
    # Non-mutating preview decision or latest decision
    decision: Optional[AdmissionDecision] = None
    if model:
        decision = challenge.gateway.authorize_inference(
            model_id=model.model_id,
            operation="challenge_preview",
            actor="challenge_ui",
            target_environment="research_sandbox",
        )

    stages = build_journey_stages(model, evaluation, passport, decision)
    render_clearance_journey(stages, key_prefix=f"chal_{mission['id']}")

    v1, v2 = st.columns(2)
    with v1:
        sig_ok, sig_msg, _ = (
            challenge.gateway.verify_passport(passport.passport_id, verify_disk_integrity=False)
            if passport
            else (None, "", None)
        )
        render_digital_passport_credential(model, passport, signature_valid=sig_ok, verify_reason=sig_msg)
    with v2:
        render_live_gateway_diagram(model, decision)

    if m_state.get("last_outcome"):
        st.info(
            f"**Latest Backend Outcome:** {m_state['last_outcome']}  \n"
            f"**Audit Event Recorded:** `{m_state.get('last_audit_event') or 'None'}`"
        )


def _render_live_clearance_center() -> None:
    """Visual centerpiece for live RAM++ & registered checkpoint clearance."""
    gateway = get_gateway()
    models = gateway.store.list_models()
    ram_ckpt = get_ram_plus_paths()["checkpoint_path"]
    ram_registered = bool(gateway.store.find_models_by_checkpoint_path(ram_ckpt)) if ram_ckpt.is_file() else False

    # Compact Control & Authority Strip
    c_mod, c_role, c_reg = st.columns([2.4, 1.8, 1.5])
    with c_mod:
        model_options = {f"{m.name} v{m.version} [{m.status}]": m.model_id for m in models}
        selected_model_id: Optional[str] = None
        if model_options:
            chosen_lbl = st.selectbox("Target Model", list(model_options.keys()), key="cc_model_sel")
            selected_model_id = model_options[chosen_lbl]
        else:
            st.warning("No models registered yet. Register local RAM++ or switch to the Clearance Challenge.")
    with c_role:
        role_label = st.selectbox(
            "Backend Authority Role",
            list(_ROLE_LABELS.keys()),
            key="cc_auth_role",
            help="Enforced cryptographically in the backend via HMAC-signed tokens. Operators/Viewers cannot issue passports, revoke, or approve recovery.",
        )
        auth_token = _issue_session_token(gateway, role_label)
    with c_reg:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if ram_ckpt.is_file() and not ram_registered:
            if st.button("⚡ Register Local RAM++", type="primary", key="cc_reg_rampp", use_container_width=True):
                with st.spinner("Inspecting RAM++ checkpoint safely without loading..."):
                    res = register_workspace_rampp_baseline(gateway)
                if res.get("available"):
                    st.rerun()
                else:
                    st.warning(res.get("reason", "Unavailable"))
        else:
            if st.button("↻ Refresh Clearance", key="cc_refresh", use_container_width=True):
                st.rerun()

    selected_model = gateway.store.get_model(selected_model_id) if selected_model_id else None
    passport = (
        gateway.store.get_passport(selected_model.active_passport_id)
        if (selected_model and selected_model.active_passport_id)
        else None
    )
    policy = gateway.store.get_policy()
    evaluation = (
        gateway.evaluate_policy(selected_model.model_id, verify_disk_integrity=False)
        if selected_model
        else None
    )
    decision: Optional[AdmissionDecision] = None
    if selected_model:
        env_target = "research_sandbox" if selected_model.is_demo_artifact else "production"
        decision = gateway.authorize_inference(
            model_id=selected_model.model_id,
            operation="clearance_status_check",
            actor="clearance_center",
            target_environment=env_target,
        )

    # 1. Visual Centerpiece: 7-Stage Connected Pipeline
    stages = build_journey_stages(selected_model, evaluation, passport, decision)
    render_clearance_journey(stages, key_prefix="live_cc")

    # 2. Credential + Live Admission Gateway + Immediate Enforcement Controls
    col_cred, col_gw = st.columns(2)
    with col_cred:
        sig_ok, sig_msg, _ = (
            gateway.verify_passport(passport.passport_id, verify_disk_integrity=False)
            if passport
            else (None, "", None)
        )
        render_digital_passport_credential(selected_model, passport, signature_valid=sig_ok, verify_reason=sig_msg)

        if selected_model:
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                if st.button("Issue Passport", type="primary", key="cc_issue", use_container_width=True):
                    try:
                        gateway.issue_passport(selected_model.model_id, auth_token=auth_token)
                        st.rerun()
                    except (PassportLifecycleError, AuthorizationError) as exc:
                        st.error(str(exc))
            with b2:
                if st.button("Revoke", disabled=passport is None, key="cc_revoke", use_container_width=True):
                    try:
                        assert passport is not None
                        gateway.revoke_passport(passport.passport_id, reason="Operator-triggered revocation", auth_token=auth_token)
                        st.rerun()
                    except (AuthorizationError, ValueError) as exc:
                        st.error(str(exc))
            with b3:
                if st.button("Quarantine", key="cc_quarantine", use_container_width=True):
                    try:
                        gateway.quarantine_model(selected_model.model_id, reason="Manual Blue Team quarantine", auth_token=auth_token)
                        st.rerun()
                    except AuthorizationError as exc:
                        st.error(str(exc))
            with b4:
                if st.button("Recover", disabled=selected_model.status != ModelStatus.QUARANTINED.value, key="cc_recover", use_container_width=True):
                    try:
                        gateway.review_and_reverify_model(
                            selected_model.model_id,
                            reviewer=role_label,
                            review_notes="Authorized security review & reverification.",
                            auth_token=auth_token,
                        )
                        st.rerun()
                    except (AuthorizationError, PassportLifecycleError, ValueError, FileNotFoundError) as exc:
                        st.error(str(exc))

    with col_gw:
        render_live_gateway_diagram(selected_model, decision)
        if selected_model:
            with st.container(border=True):
                g1, g2 = st.columns([2, 1])
                with g1:
                    up_img = st.file_uploader("Test Image", type=["png", "jpg", "jpeg", "webp"], key="cc_gw_img", label_visibility="collapsed")
                with g2:
                    prod_mode = st.checkbox(
                        "Production Gate",
                        value=not selected_model.is_demo_artifact,
                        key="cc_prod_gate",
                        help="Production mode blocks research/demo artifacts from serving production inference.",
                    )
                if st.button("⚡ Run Protected Inference Through Gateway", type="primary", key="cc_run_inf", use_container_width=True):
                    if up_img is None:
                        st.error("Upload a PNG, JPEG, or WebP image before running protected inference.")
                    else:
                        try:
                            with Image.open(up_img) as uploaded_image:
                                img_in = uploaded_image.convert("RGB")
                            with st.spinner("Enforcing gateway admission & executing inference..."):
                                res = gateway.run_protected_inference(
                                    model_id=selected_model.model_id,
                                    image=img_in,
                                    actor=role_label,
                                    target_environment="production" if prod_mode else "research_sandbox",
                                    inference_fn=_test_inference_fn if selected_model.is_demo_artifact else None,
                                )
                            st.success(f"ADMITTED ({res['passport_id']}) · {res['latency_ms']} ms")
                            st.write("Tags:", ", ".join(res["output"].get("tags", [])))
                        except AdmissionDeniedError as exc:
                            st.error(f"GATEWAY BLOCKED [{exc.decision.verdict}]: {exc.decision.reason}")
                        except Exception as exc:
                            st.error(f"Inference error: {exc}")

    # 3. Clean 3-View Interactive Drill-Down (Visual Network / Analytics / Governance)
    st.markdown("---")
    view_mode = st.radio(
        "Inspection View",
        ["🧬 Evidence Network & Artifact Integrity", "📊 Security Analytics", "⚙️ Registry, Policy & Audit"],
        horizontal=True,
        key="cc_drill_view",
        label_visibility="collapsed",
    )

    events = gateway.store.list_events(limit=200)
    evidence_all = gateway.store.list_evidence()

    if view_mode == "🧬 Evidence Network & Artifact Integrity":
        if selected_model is None:
            st.info("Select a registered model to inspect its evidence network and artifact integrity.")
        else:
            n_col, i_col = st.columns([1.25, 1])
            with n_col:
                render_evidence_network(selected_model, evidence_all, policy, key_prefix="live_net")
                # Compact evidence binding triggers
                eb1, eb2, eb3, eb4 = st.columns(4)
                ci_ev_p = PROJECT_ROOT / "ci_out" / "rampp_gate_evidence.json"
                snap_p = PROJECT_ROOT / "ci" / "baselines" / "rampp_baseline_snapshot.json"
                prov_p = PROJECT_ROOT / "ci" / "baselines" / "rampp_baseline_provenance.json"
                runs_dir = PROJECT_ROOT / "results" / "runs"
                run_files = sorted(runs_dir.glob("*.json"), reverse=True) if runs_dir.is_dir() else []
                active_rt = st.session_state.get("current_mission_run")
                with eb1:
                    if st.button("Bind CI Gate", disabled=not ci_ev_p.is_file(), key="cc_bind_ci", use_container_width=True):
                        gateway.bind_ci_gate_file(selected_model.model_id, ci_ev_p)
                        st.rerun()
                with eb2:
                    if st.button("Bind Baseline", disabled=not (snap_p.is_file() and prov_p.is_file()), key="cc_bind_base", use_container_width=True):
                        gateway.bind_baseline_provenance_files(selected_model.model_id, snap_p, prov_p)
                        st.rerun()
                with eb3:
                    has_sess = st.session_state.get("gate_result") is not None and st.session_state.get("gate_candidate_snapshot") is not None
                    if st.button("Bind Session Gate", disabled=not has_sess, key="cc_bind_sess", use_container_width=True):
                        gateway.bind_regression_result(selected_model.model_id, st.session_state["gate_result"], st.session_state["gate_candidate_snapshot"])
                        st.rerun()
                with eb4:
                    can_bind_rt = active_rt is not None or bool(run_files)
                    if st.button("Bind Red-Team Run", disabled=not can_bind_rt, key="cc_bind_rt", use_container_width=True):
                        rt_payload = active_rt if active_rt is not None else run_files[0]
                        gateway.bind_red_team_run(selected_model.model_id, rt_payload)
                        st.rerun()
            with i_col:
                live_int = gateway.verify_model_integrity(selected_model.model_id, actor="integrity_inspector")
                render_artifact_integrity_inspector(selected_model, live_int)
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                render_passport_lifecycle_diagram(selected_model, events)

    elif view_mode == "📊 Security Analytics":
        render_security_analytics(
            models=models,
            passports=gateway.store.list_passports(),
            evidence_list=evidence_all,
            events=events,
            evaluation=evaluation,
            selected_model=selected_model,
            policy=policy,
        )

    else:
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown("##### Active Security Policy (Triggers Reverification)")
            p_age = st.number_input("Max Evidence Age (hours)", min_value=1.0, max_value=8760.0, value=float(policy.max_evidence_age_hours), key="cc_pol_age")
            p_fgsm = st.number_input("Min FGSM Tag Retention (%)", min_value=0.0, max_value=100.0, value=float(policy.min_fgsm_tag_retention), key="cc_pol_fgsm")
            p_pgd = st.number_input("Min PGD Semantic Consistency (%)", min_value=0.0, max_value=100.0, value=float(policy.min_pgd_semantic_consistency), key="cc_pol_pgd")
            p_atlas = st.checkbox("Require MITRE ATLAS Coverage", value=policy.require_atlas_coverage, key="cc_pol_atlas")
            p_rt = st.checkbox("Require Red-Team Evidence", value=policy.require_red_team_evidence, key="cc_pol_rt")
            if st.button("Save Policy & Re-Verify Approved Models", type="primary", key="cc_save_pol"):
                try:
                    updated = AdmissionPolicy(
                        policy_id=policy.policy_id,
                        name=policy.name,
                        description=policy.description,
                        require_static_safety_pass=policy.require_static_safety_pass,
                        require_sha256_match=policy.require_sha256_match,
                        require_regression_or_ci_evidence=policy.require_regression_or_ci_evidence,
                        allow_regression_warn=policy.allow_regression_warn,
                        require_atlas_coverage=p_atlas,
                        max_evidence_age_hours=float(p_age),
                        min_pgd_semantic_consistency=float(p_pgd),
                        min_fgsm_tag_retention=float(p_fgsm),
                        require_red_team_evidence=p_rt,
                        reject_gradient_masking_warning=policy.reject_gradient_masking_warning,
                        allow_gradient_masking_not_run=policy.allow_gradient_masking_not_run,
                        passport_ttl_hours=policy.passport_ttl_hours,
                        auto_quarantine_on_tamper=policy.auto_quarantine_on_tamper,
                    )
                    reverify = gateway.update_policy(updated, actor=role_label, auth_token=auth_token)
                    st.success(f"Policy updated. Reverified {len(reverify['reverified'])} model(s); demoted: {len(reverify['demoted'])}.")
                    st.rerun()
                except AuthorizationError as exc:
                    st.error(str(exc))

            with st.expander("Register Custom Checkpoint Artifact", expanded=False):
                rn = st.text_input("Model Name", value="RAM++ Custom Candidate", key="cc_reg_n")
                rv = st.text_input("Version", value="1.0.0", key="cc_reg_v")
                rp = st.text_input("Checkpoint Path", key="cc_reg_p")
                if st.button("Register Artifact", key="cc_reg_go"):
                    try:
                        rec = gateway.register_model(name=rn, version=rv, checkpoint_path=rp, provenance={"source": "manual-registration"}, actor=role_label)
                        st.success(f"Registered {rec.model_id}")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with g_col2:
            st.markdown("##### Exports & Audit Trail")
            d1, d2 = st.columns(2)
            with d1:
                if passport:
                    st.download_button(
                        "⬇ Passport JSON",
                        data=json.dumps(passport.to_dict(), indent=2).encode("utf-8"),
                        file_name=f"{passport.passport_id}.json",
                        mime="application/json",
                        use_container_width=True,
                    )
            with d2:
                if events:
                    st.download_button(
                        "⬇ Audit Events JSON",
                        data=json.dumps([e.to_dict() for e in events], indent=2).encode("utf-8"),
                        file_name="blue_team_audit_events.json",
                        mime="application/json",
                        use_container_width=True,
                    )
            if selected_model:
                with st.expander("Downstream Blue Team Integration Contract (JSON)", expanded=False):
                    st.json(gateway.get_admission_context(selected_model.model_id))

            ev_rows = [
                {
                    "Time": e.timestamp[:19] + "Z",
                    "Event": e.event_type,
                    "Verdict": e.verdict or "—",
                    "Actor": e.actor,
                    "Reason": e.reason,
                }
                for e in events[:25]
            ]
            render_table(pd.DataFrame(ev_rows), title="Recent Audit Trail", status_columns=["Verdict"])


def render_blue_team_passport_workspace() -> None:
    """Entry point for the AI Model Security Clearance Center workspace."""
    kit.inject_css()
    workspace_header(
        "Security Passport & Gateway",
        "AI Model Security Clearance Center",
        "Verify model identity, inspect artifacts, bind security evidence, and enforce admission before inference.",
    )
    st.warning(
        "Unregistered checkpoints can run when MODELSHIELD_STRICT_GATEWAY is not set to 1. "
        "Enable strict mode to require gateway admission for them; a valid passport and "
        "checkpoint-bound evidence are needed before protected inference can proceed."
    )
    inject_clearance_css()

    mode = st.radio(
        "Workspace Mode",
        ["🛡️ Live Clearance Center", "🎯 Security Clearance Challenge"],
        horizontal=True,
        key="bt_workspace_mode",
        label_visibility="collapsed",
    )

    if mode == "🎯 Security Clearance Challenge":
        _render_clearance_challenge()
    else:
        _render_live_clearance_center()
