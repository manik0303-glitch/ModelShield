"""Interactive 5-Mission Security Clearance Challenge backed by genuine Blue Team enforcement."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from blue_team.auth import AuthorizationError, Role
from blue_team.demo import _create_isolated_safe_checkpoint, _make_demo_pass_evidence, _test_inference_fn
from blue_team.gateway import AdmissionDeniedError, AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionPolicy
from blue_team.store import BlueTeamStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_BASE_DIR = PROJECT_ROOT / "results" / "blue_team" / "challenge"

MISSIONS: List[Dict[str, Any]] = [
    {
        "id": "m1_trusted_admission",
        "code": "M01",
        "title": "Trusted Model Admission",
        "objective": "Verify an untampered checkpoint, bind security evidence, issue a passport, and admit protected inference.",
        "starting_state": "Unregistered isolated model artifact awaiting clearance.",
        "threat_context": "Baseline Zero-Trust onboarding (AML.T0010 supply chain verification).",
        "steps": [
            {"id": "register", "label": "1. Register & Scan Artifact"},
            {"id": "evidence", "label": "2. Bind Security Evidence"},
            {"id": "passport", "label": "3. Issue Security Passport"},
            {"id": "infer", "label": "4. Run Protected Inference"},
        ],
    },
    {
        "id": "m2_integrity_violation",
        "code": "M02",
        "title": "Checkpoint Integrity Violation",
        "objective": "Detect unauthorized modification of an admitted artifact before loading and quarantine it automatically.",
        "starting_state": "Admitted model with ACTIVE passport.",
        "threat_context": "Post-approval file tampering (AML.T0010 / AML.T0018).",
        "steps": [
            {"id": "setup", "label": "1. Prepare Admitted Model"},
            {"id": "tamper", "label": "2. Modify Artifact Bytes"},
            {"id": "enforce", "label": "3. Test Gateway Enforcement"},
        ],
    },
    {
        "id": "m3_missing_evidence",
        "code": "M03",
        "title": "Missing Security Evidence",
        "objective": "Confirm Zero-Trust policy blocks passport issuance and deployment when security evaluation evidence is missing.",
        "starting_state": "Newly registered candidate without test evidence.",
        "threat_context": "Unverified model deployment attempt.",
        "steps": [
            {"id": "register", "label": "1. Register Untested Candidate"},
            {"id": "attempt_issue", "label": "2. Attempt Passport Issuance"},
            {"id": "attempt_infer", "label": "3. Attempt Protected Inference"},
        ],
    },
    {
        "id": "m4_revoked_passport",
        "code": "M04",
        "title": "Revoked Passport & Blocked Inference",
        "objective": "Revoke an active Security Passport during an incident and verify immediate inference denial.",
        "starting_state": "Admitted model actively serving inference.",
        "threat_context": "Emergency credential revocation response.",
        "steps": [
            {"id": "setup", "label": "1. Verify Initial Admitted State"},
            {"id": "revoke", "label": "2. Revoke Passport (Security Officer)"},
            {"id": "enforce", "label": "3. Attempt Subsequent Inference"},
        ],
    },
    {
        "id": "m5_authorized_recovery",
        "code": "M05",
        "title": "Authorized Recovery & Readmission",
        "objective": "Verify RBAC rejects unprivileged recovery, then restore clean artifact as Security Officer to resume service.",
        "starting_state": "Quarantined model after integrity alert.",
        "threat_context": "Separation of duties & verified incident recovery.",
        "steps": [
            {"id": "setup", "label": "1. Stage Quarantined Incident"},
            {"id": "unauth_recover", "label": "2. Attempt Operator Recovery (RBAC Test)"},
            {"id": "restore_recover", "label": "3. Restore Artifact & Officer Readmission"},
            {"id": "infer", "label": "4. Verify Restored Protected Inference"},
        ],
    },
]


class SecurityClearanceChallenge:
    """Stateful runner for interactive Blue Team missions on isolated test artifacts."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir or CHALLENGE_BASE_DIR).resolve()
        self.art_dir = self.base_dir / "artifacts"
        self.store_dir = self.base_dir / "store"
        self.state_file = self.base_dir / "challenge_state.json"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.art_dir.mkdir(parents=True, exist_ok=True)

        self.store = BlueTeamStore(store_dir=self.store_dir)
        policy = AdmissionPolicy(
            policy_id="challenge-zero-trust",
            name="Clearance Challenge Zero-Trust Policy",
            min_fgsm_tag_retention=50.0,
            min_pgd_semantic_consistency=20.0,
            require_atlas_coverage=True,
            auto_quarantine_on_tamper=True,
        )
        if not any(p.policy_id == policy.policy_id for p in self.store.list_policies()):
            self.store.save_policy(policy, set_active=True)

        self.gateway = AdmissionGateway(store=self.store, strict_auth=True)
        self.officer_token = self.gateway.authority.issue_token(
            subject="sec_officer_lead",
            role=Role.SECURITY_OFFICER,
        )
        self.operator_token = self.gateway.authority.issue_token(
            subject="ml_operator_01",
            role=Role.OPERATOR,
        )

    def reset_mission(self, mission_id: str) -> None:
        """Reset a mission's isolated state."""
        state = self._load_state()
        state.pop(mission_id, None)
        self._save_state(state)

    def reset_all(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)
        self.__init__(self.base_dir)

    def _load_state(self) -> Dict[str, Any]:
        import json

        if not self.state_file.is_file():
            return {}
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_state(self, state: Dict[str, Any]) -> None:
        import json

        self.state_file.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    def get_mission_state(self, mission_id: str) -> Dict[str, Any]:
        return dict(self._load_state().get(mission_id, {"completed_steps": [], "logs": [], "model_id": None}))

    def _update_mission(
        self,
        mission_id: str,
        *,
        step_id: str,
        model_id: Optional[str],
        outcome: str,
        inference_status: str,
        audit_event: Optional[str],
        completed: bool = False,
    ) -> Dict[str, Any]:
        all_state = self._load_state()
        m_state = dict(all_state.get(mission_id, {"completed_steps": [], "logs": [], "model_id": model_id}))
        if step_id not in m_state["completed_steps"]:
            m_state["completed_steps"].append(step_id)
        if model_id:
            m_state["model_id"] = model_id
        m_state["last_outcome"] = outcome
        m_state["inference_status"] = inference_status
        m_state["last_audit_event"] = audit_event
        if completed:
            m_state["completed"] = True
        m_state["logs"].append({
            "step": step_id,
            "outcome": outcome,
            "inference_status": inference_status,
            "audit_event": audit_event,
        })
        all_state[mission_id] = m_state
        self._save_state(all_state)
        return m_state

    def execute_step(self, mission_id: str, step_id: str) -> Dict[str, Any]:
        """Execute a genuine backend security operation for the selected mission step."""
        pid = "challenge-zero-trust"
        latest_events = lambda mid: (self.store.list_events(model_id=mid, limit=1)[0].event_type if self.store.list_events(model_id=mid, limit=1) else None)

        if mission_id == "m1_trusted_admission":
            mid = "chal-m1-trusted"
            ckpt = self.art_dir / "m1_trusted.pth"
            if step_id == "register":
                _create_isolated_safe_checkpoint(ckpt, seed=11)
                rec = self.gateway.register_model(
                    model_id=mid, name="RAM++ Trusted Artifact", version="1.0.0",
                    checkpoint_path=ckpt, provenance={"source": "verified-release-ci"},
                    actor="ml_operator_01", is_demo_artifact=True,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Registered & scanned cleanly ({rec.static_safety.get('pickle_ops_scanned', 0)} opcodes, 0 blocked).",
                    inference_status="NOT_TESTED", audit_event=latest_events(mid),
                )
            if step_id == "evidence":
                rec = self.store.get_model(mid)
                if not rec:
                    return self.execute_step(mission_id, "register")
                self.gateway.bind_evidence(_make_demo_pass_evidence(mid, rec.version, rec.sha256, status="PASS"))
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome="Bound passing Regression/CI Gate & MITRE ATLAS evidence to checkpoint SHA-256.",
                    inference_status="NOT_TESTED", audit_event=latest_events(mid),
                )
            if step_id == "passport":
                p = self.gateway.issue_passport(mid, policy_id=pid, auth_token=self.officer_token)
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Issued signed Security Passport {p.passport_id}.",
                    inference_status="READY", audit_event=latest_events(mid),
                )
            if step_id == "infer":
                out = self.gateway.run_protected_inference(
                    model_id=mid, image="challenge_sample.png", actor="sandbox_client",
                    target_environment="research_sandbox", inference_fn=_test_inference_fn,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Gateway ADMITTED request ({out['passport_id']}). Protected inference returned tags: {out['output']['tags']}.",
                    inference_status="ADMITTED", audit_event=latest_events(mid), completed=True,
                )

        elif mission_id == "m2_integrity_violation":
            mid = "chal-m2-integrity"
            ckpt = self.art_dir / "m2_integrity.pth"
            if step_id == "setup":
                _create_isolated_safe_checkpoint(ckpt, seed=22)
                rec = self.gateway.register_model(
                    model_id=mid, name="RAM++ Integrity Watch", version="1.0.0",
                    checkpoint_path=ckpt, provenance={"source": "verified-release-ci"},
                    is_demo_artifact=True,
                )
                self.gateway.bind_evidence(_make_demo_pass_evidence(mid, rec.version, rec.sha256, status="PASS"))
                p = self.gateway.issue_passport(mid, policy_id=pid, auth_token=self.officer_token)
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Baseline model admitted with passport {p.passport_id}.",
                    inference_status="ADMITTED", audit_event=latest_events(mid),
                )
            if step_id == "tamper":
                if not ckpt.is_file():
                    self.execute_step(mission_id, "setup")
                with ckpt.open("ab") as fh:
                    fh.write(b"\x00SIMULATED_TAMPER")
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome="Appended unauthorized bytes to isolated artifact on disk (fingerprint altered).",
                    inference_status="PENDING_CHECK", audit_event=latest_events(mid),
                )
            if step_id == "enforce":
                model_loaded = False
                def _guard(r, i):
                    nonlocal model_loaded
                    model_loaded = True
                    return _test_inference_fn(r, i)
                try:
                    self.gateway.run_protected_inference(
                        model_id=mid, image="challenge_sample.png",
                        target_environment="research_sandbox", inference_fn=_guard,
                    )
                except AdmissionDeniedError as exc:
                    return self._update_mission(
                        mission_id, step_id=step_id, model_id=mid,
                        outcome=f"BLOCKED BEFORE LOAD (model_loaded={model_loaded}): [{exc.decision.verdict}] {exc.decision.reason}",
                        inference_status="QUARANTINED", audit_event=latest_events(mid), completed=True,
                    )

        elif mission_id == "m3_missing_evidence":
            mid = "chal-m3-missing"
            ckpt = self.art_dir / "m3_missing.pth"
            if step_id == "register":
                _create_isolated_safe_checkpoint(ckpt, seed=33)
                self.gateway.register_model(
                    model_id=mid, name="RAM++ Unverified Candidate", version="1.2.0-rc1",
                    checkpoint_path=ckpt, provenance={"source": "untested-feature-branch"},
                    is_demo_artifact=True,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome="Registered candidate without any Regression/CI Gate evaluation evidence.",
                    inference_status="UNVERIFIED", audit_event=latest_events(mid),
                )
            if step_id == "attempt_issue":
                try:
                    self.gateway.issue_passport(mid, policy_id=pid, auth_token=self.officer_token)
                except PassportLifecycleError as exc:
                    return self._update_mission(
                        mission_id, step_id=step_id, model_id=mid,
                        outcome=f"Passport Issuance DENIED by policy: {exc}",
                        inference_status="REJECTED", audit_event=latest_events(mid),
                    )
            if step_id == "attempt_infer":
                try:
                    self.gateway.run_protected_inference(
                        model_id=mid, image="challenge_sample.png",
                        target_environment="research_sandbox", inference_fn=_test_inference_fn,
                    )
                except AdmissionDeniedError as exc:
                    return self._update_mission(
                        mission_id, step_id=step_id, model_id=mid,
                        outcome=f"Deployment & Inference DENIED: {exc.decision.reason}",
                        inference_status="DENIED", audit_event=latest_events(mid), completed=True,
                    )

        elif mission_id == "m4_revoked_passport":
            mid = "chal-m4-revoked"
            ckpt = self.art_dir / "m4_revoked.pth"
            if step_id == "setup":
                _create_isolated_safe_checkpoint(ckpt, seed=44)
                rec = self.gateway.register_model(
                    model_id=mid, name="RAM++ Production Candidate", version="2.0.0",
                    checkpoint_path=ckpt, provenance={"source": "verified-release-ci"},
                    is_demo_artifact=True,
                )
                self.gateway.bind_evidence(_make_demo_pass_evidence(mid, rec.version, rec.sha256, status="PASS"))
                p = self.gateway.issue_passport(mid, policy_id=pid, auth_token=self.officer_token)
                self.gateway.run_protected_inference(
                    model_id=mid, image="challenge_sample.png",
                    target_environment="research_sandbox", inference_fn=_test_inference_fn,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Passport {p.passport_id} active and serving protected inference.",
                    inference_status="ADMITTED", audit_event=latest_events(mid),
                )
            if step_id == "revoke":
                rec = self.store.get_model(mid)
                assert rec and rec.active_passport_id
                p = self.gateway.revoke_passport(
                    rec.active_passport_id,
                    reason="Security advisory CVE-2026-RAMPP-DEMO: immediate withdrawal",
                    auth_token=self.officer_token,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Passport {p.passport_id} REVOKED by Security Officer.",
                    inference_status="REVOKED", audit_event=latest_events(mid),
                )
            if step_id == "enforce":
                try:
                    self.gateway.run_protected_inference(
                        model_id=mid, image="challenge_sample.png",
                        target_environment="research_sandbox", inference_fn=_test_inference_fn,
                    )
                except AdmissionDeniedError as exc:
                    return self._update_mission(
                        mission_id, step_id=step_id, model_id=mid,
                        outcome=f"Subsequent inference immediately DENIED: {exc.decision.reason}",
                        inference_status="DENIED", audit_event=latest_events(mid), completed=True,
                    )

        elif mission_id == "m5_authorized_recovery":
            mid = "chal-m5-recovery"
            ckpt = self.art_dir / "m5_recovery.pth"
            backup = self.art_dir / "m5_recovery.clean.bak"
            if step_id == "setup":
                _create_isolated_safe_checkpoint(ckpt, seed=55)
                shutil.copy2(ckpt, backup)
                rec = self.gateway.register_model(
                    model_id=mid, name="RAM++ Recoverable Artifact", version="1.0.0",
                    checkpoint_path=ckpt, provenance={"source": "verified-release-ci"},
                    is_demo_artifact=True,
                )
                self.gateway.bind_evidence(_make_demo_pass_evidence(mid, rec.version, rec.sha256, status="PASS"))
                self.gateway.issue_passport(mid, policy_id=pid, auth_token=self.officer_token)
                with ckpt.open("ab") as fh:
                    fh.write(b"\x00INCIDENT")
                self.gateway.verify_model_integrity(mid)
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome="Model quarantined due to integrity violation; clean verified backup held offline.",
                    inference_status="QUARANTINED", audit_event=latest_events(mid),
                )
            if step_id == "unauth_recover":
                try:
                    self.gateway.review_and_reverify_model(
                        mid, reviewer="ml_operator_01", review_notes="Self-clearing quarantine",
                        auth_token=self.operator_token, policy_id=pid,
                    )
                except AuthorizationError as exc:
                    return self._update_mission(
                        mission_id, step_id=step_id, model_id=mid,
                        outcome=f"Backend RBAC blocked Operator recovery (separation of duties): {exc}",
                        inference_status="QUARANTINED", audit_event=latest_events(mid),
                    )
            if step_id == "restore_recover":
                if backup.is_file():
                    shutil.copy2(backup, ckpt)
                m_res, _, p_res = self.gateway.review_and_reverify_model(
                    mid, reviewer="sec_officer_lead",
                    review_notes="Restored verified artifact; SHA-256 & gate evidence reverified.",
                    auth_token=self.officer_token, issue_new_passport=True, policy_id=pid,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Security Officer verified restoration -> status={m_res.status}, new passport={p_res.passport_id if p_res else 'None'}.",
                    inference_status="READY", audit_event=latest_events(mid),
                )
            if step_id == "infer":
                out = self.gateway.run_protected_inference(
                    model_id=mid, image="challenge_sample.png",
                    target_environment="research_sandbox", inference_fn=_test_inference_fn,
                )
                return self._update_mission(
                    mission_id, step_id=step_id, model_id=mid,
                    outcome=f"Recovered model ADMITTED ({out['passport_id']}) and serving protected inference.",
                    inference_status="ADMITTED", audit_event=latest_events(mid), completed=True,
                )

        raise ValueError(f"Unknown mission/step: {mission_id}/{step_id}")
