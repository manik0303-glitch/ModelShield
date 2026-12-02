"""ModelShield Blue Team Admission Gateway & Security Passport Lifecycle Engine."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from blue_team.artifact_safety import compute_file_sha256, inspect_checkpoint_safety
from blue_team.auth import (
    PRIVILEGED_GOVERNANCE_ROLES,
    PRIVILEGED_PASSPORT_ROLES,
    AuthorityManager,
    AuthorizationError,
    Role,
)
from blue_team.evidence_binder import (
    bind_baseline_provenance_evidence,
    bind_ci_gate_evidence,
    bind_gradient_masking_evidence,
    bind_red_team_run_evidence,
    bind_regression_gate_result,
    build_static_safety_evidence,
    load_json_file,
)
from blue_team.models import (
    AdmissionDecision,
    AdmissionPolicy,
    AdmissionVerdict,
    CheckStatus,
    ModelRecord,
    ModelStatus,
    PassportStatus,
    PipelineCheckpoint,
    PolicyEvaluationResult,
    SecurityEvidenceRecord,
    SecurityEvent,
    SecurityPassport,
    parse_iso_utc,
    utc_now_iso,
)
from blue_team.store import BlueTeamStore
from evaluation.atlas_mapping import ATLAS_RELEASE


class AdmissionDeniedError(PermissionError):
    """Raised when the Admission Gateway blocks model loading or inference."""

    def __init__(self, decision: AdmissionDecision) -> None:
        self.decision = decision
        super().__init__(f"[{decision.verdict}] {decision.reason}")


class PassportLifecycleError(ValueError):
    """Raised when passport issuance, renewal, or verification fails."""


class AdmissionGateway:
    """
    Zero-Trust AI Model Security Passport & Admission Gateway.

    Enforces model identity, static safety, SHA-256 artifact integrity,
    bound security evidence, and passport validity before model loading or inference.
    """

    def __init__(
        self,
        store: Optional[BlueTeamStore] = None,
        *,
        secret_key: Optional[str] = None,
        strict_auth: Optional[bool] = None,
    ) -> None:
        self.store = store or BlueTeamStore()
        self._secret_key = self._resolve_signing_secret(secret_key)
        self.authority = AuthorityManager(self._secret_key)
        self.strict_auth = (
            strict_auth
            if strict_auth is not None
            else os.environ.get("MODELSHIELD_STRICT_AUTH", "0") == "1"
        )

    def _authorize_privileged(
        self,
        *,
        operation: str,
        required_roles: frozenset[str],
        auth_token: Optional[str],
        fallback_actor: str,
        model_id: Optional[str] = None,
    ) -> str:
        """Enforce backend role authorization when auth_token is provided or strict_auth is enabled."""
        if auth_token is None and not self.strict_auth:
            return fallback_actor
        try:
            principal = self.authority.verify_token(auth_token or "", required_roles=required_roles)
            return f"{principal.subject} ({principal.role})"
        except AuthorizationError as exc:
            self._record_event(
                event_type="AUTHORIZATION_DENIED",
                severity="HIGH",
                actor=fallback_actor,
                model_id=model_id,
                verdict=AdmissionVerdict.DENY.value,
                reason=f"Unauthorized '{operation}': {exc}",
                atlas_techniques=["AML.T0018"],
            )
            raise

    def _resolve_signing_secret(self, explicit_secret: Optional[str]) -> bytes:
        if explicit_secret:
            return explicit_secret.encode("utf-8")
        env_secret = os.environ.get("MODELSHIELD_PASSPORT_SECRET")
        if env_secret:
            return env_secret.encode("utf-8")
        key_file = self.store.store_dir / ".gateway_signing_key"
        if key_file.is_file():
            raw = key_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw.encode("utf-8")
        generated = secrets.token_hex(32)
        key_file.write_text(generated, encoding="utf-8")
        return generated.encode("utf-8")

    def _sign_passport(self, passport: SecurityPassport) -> str:
        payload_bytes = json.dumps(passport.canonical_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._secret_key, payload_bytes, hashlib.sha256).hexdigest()

    def _verify_passport_signature(self, passport: SecurityPassport) -> bool:
        if not passport.signature_digest:
            return False
        expected = self._sign_passport(passport)
        return hmac.compare_digest(expected, passport.signature_digest)

    def _record_event(
        self,
        *,
        event_type: str,
        severity: str,
        actor: str,
        reason: str,
        model_id: Optional[str] = None,
        passport_id: Optional[str] = None,
        verdict: Optional[str] = None,
        atlas_techniques: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> SecurityEvent:
        event = SecurityEvent(
            event_id=f"evt-{uuid.uuid4().hex[:12]}",
            timestamp=utc_now_iso(),
            event_type=event_type,
            severity=severity,
            actor=actor,
            model_id=model_id,
            passport_id=passport_id,
            verdict=verdict,
            reason=reason,
            atlas_techniques=list(atlas_techniques or []),
            details=dict(details or {}),
        )
        return self.store.append_event(event)

    # ------------------------------------------------------------------
    # 1. Registry & Static Safety & Integrity Verification
    # ------------------------------------------------------------------
    def register_model(
        self,
        *,
        model_id: Optional[str] = None,
        name: str,
        version: str,
        architecture: str = "ram_plus_swin_large",
        checkpoint_path: str | Path,
        provenance: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        actor: str = "operator",
        is_demo_artifact: bool = False,
        deployment_tier: Optional[str] = None,
    ) -> ModelRecord:
        """Register a checkpoint with static non-executing safety inspection and SHA-256 fingerprint."""
        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        safety = inspect_checkpoint_safety(ckpt_path)
        assigned_id = model_id or f"{name.lower().replace(' ', '-')}-{version}-{safety.sha256[:8]}"
        now = utc_now_iso()

        policy = self.store.get_policy()
        initial_status = ModelStatus.REGISTERED.value
        quarantine_reason = None
        if not safety.safe:
            initial_status = ModelStatus.QUARANTINED.value if policy.auto_quarantine_on_tamper else ModelStatus.REJECTED.value
            quarantine_reason = "; ".join(safety.errors) or "Static artifact safety inspection failed."

        resolved_tier = deployment_tier or ("research_sandbox" if is_demo_artifact else "production")
        record = ModelRecord(
            model_id=assigned_id,
            name=name,
            version=version,
            architecture=architecture,
            checkpoint_path=str(ckpt_path),
            sha256=safety.sha256,
            file_size_bytes=safety.file_size_bytes,
            provenance=dict(provenance or {}),
            config=dict(config or {}),
            status=initial_status,
            registered_at=now,
            updated_at=now,
            registered_by=actor,
            quarantine_reason=quarantine_reason,
            static_safety=safety.to_dict(),
            is_demo_artifact=is_demo_artifact,
            deployment_tier=resolved_tier,
        )
        self.store.save_model(record)

        static_ev = build_static_safety_evidence(record)
        self.store.save_evidence(static_ev)

        if initial_status == ModelStatus.QUARANTINED.value:
            self._record_event(
                event_type="MODEL_QUARANTINED_ON_REGISTER",
                severity="CRITICAL",
                actor=actor,
                model_id=record.model_id,
                verdict=AdmissionVerdict.QUARANTINE.value,
                reason=quarantine_reason or "Static safety failed.",
                atlas_techniques=["AML.T0010", "AML.T0018"],
                details={"blocked_globals": safety.blocked_globals, "sha256": safety.sha256},
            )
        else:
            self._record_event(
                event_type="MODEL_REGISTERED",
                severity="INFO",
                actor=actor,
                model_id=record.model_id,
                reason=f"Registered {record.name} v{record.version} (sha256={record.sha256[:12]}...).",
                atlas_techniques=["AML.T0010"],
                details={"checkpoint_path": record.checkpoint_path, "sha256": record.sha256},
            )
        return record

    def verify_model_integrity(
        self,
        model_id: str,
        *,
        actor: str = "integrity_monitor",
        quarantine_on_mismatch: Optional[bool] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Re-verify on-disk SHA-256 and static safety without executing checkpoint code."""
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        policy = self.store.get_policy()
        auto_quarantine = policy.auto_quarantine_on_tamper if quarantine_on_mismatch is None else quarantine_on_mismatch
        ckpt_path = Path(model.checkpoint_path)

        if not ckpt_path.is_file():
            reason = f"Checkpoint file missing at {ckpt_path}."
            if auto_quarantine:
                self.quarantine_model(model_id, reason=reason, actor=actor)
            return False, reason, {"expected_sha256": model.sha256, "actual_sha256": None}

        safety = inspect_checkpoint_safety(ckpt_path)
        actual_sha = safety.sha256
        hash_matches = actual_sha.lower() == model.sha256.lower()

        if not hash_matches or not safety.safe:
            reasons = []
            if not hash_matches:
                reasons.append(
                    f"SHA-256 integrity mismatch (expected {model.sha256[:12]}..., observed {actual_sha[:12]}...)."
                )
            if not safety.safe:
                reasons.append("; ".join(safety.errors) or "Static artifact safety scan failed.")
            reason_text = " ".join(reasons)
            if auto_quarantine:
                self._apply_quarantine(model_id, reason=reason_text, actor=actor)
            self._record_event(
                event_type="INTEGRITY_VIOLATION",
                severity="CRITICAL",
                actor=actor,
                model_id=model_id,
                passport_id=model.active_passport_id,
                verdict=AdmissionVerdict.QUARANTINE.value if auto_quarantine else AdmissionVerdict.DENY.value,
                reason=reason_text,
                atlas_techniques=["AML.T0010", "AML.T0018"],
                details={"expected_sha256": model.sha256, "actual_sha256": actual_sha, "safe": safety.safe},
            )
            return False, reason_text, {
                "expected_sha256": model.sha256,
                "actual_sha256": actual_sha,
                "static_safety": safety.to_dict(),
            }

        model.static_safety = safety.to_dict()
        model.updated_at = utc_now_iso()
        self.store.save_model(model)
        return True, f"Integrity verified (sha256={actual_sha[:12]}...).", {
            "expected_sha256": model.sha256,
            "actual_sha256": actual_sha,
            "static_safety": safety.to_dict(),
        }

    # ------------------------------------------------------------------
    # 2. Security Evidence Binding
    # ------------------------------------------------------------------
    def bind_evidence(self, record: SecurityEvidenceRecord, *, actor: str = "evidence_collector") -> SecurityEvidenceRecord:
        model = self.store.get_model(record.model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {record.model_id}")
        self.store.save_evidence(record)
        self._record_event(
            event_type="EVIDENCE_BOUND",
            severity="WARN" if record.status in ("FAIL", "WARN") else "INFO",
            actor=actor,
            model_id=record.model_id,
            reason=f"Bound {record.source_module} evidence ({record.status}): {record.summary}",
            atlas_techniques=[
                str(m.get("technique_id"))
                for m in record.atlas_mappings
                if isinstance(m, dict) and m.get("technique_id")
            ],
            details={"evidence_id": record.evidence_id, "checkpoint_sha256": record.checkpoint_sha256},
        )
        return record

    def bind_ci_gate_file(
        self, model_id: str, evidence_json_path: str | Path, *, actor: str = "ci_collector"
    ) -> SecurityEvidenceRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        payload = load_json_file(evidence_json_path)
        record = bind_ci_gate_evidence(model, payload, source_ref=str(Path(evidence_json_path).resolve()))
        return self.bind_evidence(record, actor=actor)

    def bind_baseline_provenance_files(
        self,
        model_id: str,
        snapshot_json_path: str | Path,
        provenance_json_path: str | Path,
        *,
        actor: str = "baseline_collector",
    ) -> SecurityEvidenceRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        snap = load_json_file(snapshot_json_path)
        prov = load_json_file(provenance_json_path)
        record = bind_baseline_provenance_evidence(
            model,
            snap,
            prov,
            source_ref=str(Path(provenance_json_path).resolve()),
        )
        return self.bind_evidence(record, actor=actor)

    def bind_regression_result(
        self,
        model_id: str,
        gate_result: Any,
        candidate_snapshot: Any,
        *,
        source_ref: Optional[str] = None,
        actor: str = "regression_gate",
    ) -> SecurityEvidenceRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        record = bind_regression_gate_result(model, gate_result, candidate_snapshot, source_ref=source_ref)
        return self.bind_evidence(record, actor=actor)

    def bind_red_team_run(
        self,
        model_id: str,
        run_json_path_or_dict: str | Path | Dict[str, Any],
        *,
        checkpoint_sha256_override: Optional[str] = None,
        actor: str = "red_team_collector",
    ) -> SecurityEvidenceRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        if isinstance(run_json_path_or_dict, dict):
            payload = run_json_path_or_dict
            ref = None
        else:
            p = Path(run_json_path_or_dict)
            payload = load_json_file(p)
            ref = str(p.resolve())
        record = bind_red_team_run_evidence(
            model, payload, checkpoint_sha256_override=checkpoint_sha256_override, source_ref=ref
        )
        return self.bind_evidence(record, actor=actor)

    def bind_gradient_masking(
        self,
        model_id: str,
        report: Dict[str, Any],
        *,
        checkpoint_sha256_override: Optional[str] = None,
        actor: str = "gradient_masking_detector",
    ) -> SecurityEvidenceRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        record = bind_gradient_masking_evidence(
            model, report, checkpoint_sha256_override=checkpoint_sha256_override
        )
        return self.bind_evidence(record, actor=actor)

    # ------------------------------------------------------------------
    # 3. Policy Evaluation Pipeline
    # ------------------------------------------------------------------
    def _is_evidence_fresh(self, ev: SecurityEvidenceRecord, max_age_hours: float) -> Tuple[bool, str]:
        gen_dt = parse_iso_utc(ev.generated_at)
        if gen_dt is None:
            return False, "Missing or unparseable evidence timestamp."
        now = parse_iso_utc(utc_now_iso())
        assert now is not None
        age_hours = (now - gen_dt).total_seconds() / 3600.0
        if age_hours > max_age_hours:
            return False, f"Evidence is stale ({age_hours:.1f}h > {max_age_hours:.1f}h limit)."
        return True, f"Fresh ({age_hours:.1f}h old)."

    def evaluate_policy(
        self,
        model_id: str,
        *,
        policy_id: Optional[str] = None,
        verify_disk_integrity: bool = True,
    ) -> PolicyEvaluationResult:
        """Evaluate every Zero-Trust admission checkpoint for a registered model."""
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        policy = self.store.get_policy(policy_id)

        stages: List[PipelineCheckpoint] = []
        blocking: List[str] = []
        warnings: List[str] = []
        matched_ids: List[str] = []
        atlas_map: Dict[str, Dict[str, Any]] = {}

        # Stage 1: Identity & Provenance
        has_provenance = bool(model.name and model.version and model.architecture and model.provenance.get("source"))
        if has_provenance:
            stages.append(
                PipelineCheckpoint(
                    stage_id="identity_provenance",
                    label="Identity & Provenance",
                    status=CheckStatus.PASS.value,
                    detail=f"{model.name} v{model.version} ({model.architecture}) from {model.provenance.get('source')}",
                    atlas_techniques=["AML.T0010"],
                )
            )
        else:
            msg = "Incomplete model identity or provenance metadata (source required)."
            stages.append(
                PipelineCheckpoint(
                    stage_id="identity_provenance",
                    label="Identity & Provenance",
                    status=CheckStatus.FAIL.value,
                    detail=msg,
                    atlas_techniques=["AML.T0010"],
                )
            )
            blocking.append(msg)

        # Stage 2: Static Artifact Safety
        safety = model.static_safety or {}
        if safety.get("safe") is True and not safety.get("blocked_globals"):
            stages.append(
                PipelineCheckpoint(
                    stage_id="static_safety",
                    label="Static Artifact Safety",
                    status=CheckStatus.PASS.value,
                    detail=f"Safe {safety.get('format_type', 'checkpoint')} ({safety.get('pickle_ops_scanned', 0)} ops scanned, 0 blocked globals).",
                    atlas_techniques=["AML.T0010", "AML.T0018"],
                )
            )
        else:
            msg = "; ".join(safety.get("errors") or ["Static artifact safety check failed or missing."])
            stages.append(
                PipelineCheckpoint(
                    stage_id="static_safety",
                    label="Static Artifact Safety",
                    status=CheckStatus.FAIL.value,
                    detail=msg,
                    atlas_techniques=["AML.T0010", "AML.T0018"],
                )
            )
            if policy.require_static_safety_pass:
                blocking.append(msg)

        # Stage 3: Live Artifact Integrity (SHA-256)
        if model.status == ModelStatus.QUARANTINED.value:
            msg = f"Model is QUARANTINED: {model.quarantine_reason or 'Requires authorized review and reverification.'}"
            stages.append(
                PipelineCheckpoint(
                    stage_id="artifact_integrity",
                    label="Artifact Integrity (SHA-256)",
                    status=CheckStatus.FAIL.value,
                    detail=msg,
                    atlas_techniques=["AML.T0010", "AML.T0018"],
                )
            )
            blocking.append(msg)
        elif verify_disk_integrity:
            ok_int, int_msg, _ = self.verify_model_integrity(model_id, quarantine_on_mismatch=policy.auto_quarantine_on_tamper)
            # Refresh model after verify
            model = self.store.get_model(model_id) or model
            stages.append(
                PipelineCheckpoint(
                    stage_id="artifact_integrity",
                    label="Artifact Integrity (SHA-256)",
                    status=CheckStatus.PASS.value if ok_int else CheckStatus.FAIL.value,
                    detail=int_msg,
                    atlas_techniques=["AML.T0010", "AML.T0018"],
                )
            )
            if not ok_int and policy.require_sha256_match:
                blocking.append(int_msg)
        else:
            stages.append(
                PipelineCheckpoint(
                    stage_id="artifact_integrity",
                    label="Artifact Integrity (SHA-256)",
                    status=CheckStatus.PASS.value,
                    detail=f"Registered SHA-256 {model.sha256[:12]}... (disk check skipped).",
                    atlas_techniques=["AML.T0010"],
                )
            )

        # Gather evidence strictly matching model_id & checkpoint_sha256
        all_ev = self.store.list_evidence(model_id=model_id)
        matching_ev = [
            e
            for e in all_ev
            if e.checkpoint_sha256.lower() == model.sha256.lower() and e.model_version == model.version
        ]

        # Stage 4: Evidence Binding & Freshness
        security_modules = [e for e in matching_ev if e.source_module in ("ci_gate", "regression_gate")]
        fresh_sec_ev: List[SecurityEvidenceRecord] = []
        stale_reasons: List[str] = []
        for ev in security_modules:
            fresh, f_msg = self._is_evidence_fresh(ev, policy.max_evidence_age_hours)
            if fresh:
                fresh_sec_ev.append(ev)
                matched_ids.append(ev.evidence_id)
            else:
                stale_reasons.append(f"{ev.evidence_id}: {f_msg}")

        if fresh_sec_ev:
            stages.append(
                PipelineCheckpoint(
                    stage_id="evidence_binding",
                    label="Security Evidence Binding",
                    status=CheckStatus.PASS.value,
                    detail=f"{len(fresh_sec_ev)} fresh hash-bound gate evidence record(s) matched SHA-256 {model.sha256[:12]}...",
                    evidence_ref=fresh_sec_ev[0].evidence_id,
                    atlas_techniques=["AML.T0010"],
                )
            )
        else:
            if stale_reasons:
                msg = f"All bound gate evidence is stale: {'; '.join(stale_reasons)}"
            elif all_ev:
                msg = "No gate evidence matches the current version and SHA-256 fingerprint."
            else:
                msg = "Missing required Regression / CI Gate security evidence."
            stages.append(
                PipelineCheckpoint(
                    stage_id="evidence_binding",
                    label="Security Evidence Binding",
                    status=CheckStatus.FAIL.value if policy.require_regression_or_ci_evidence else CheckStatus.NOT_RUN.value,
                    detail=msg,
                    atlas_techniques=["AML.T0010"],
                )
            )
            if policy.require_regression_or_ci_evidence:
                blocking.append(msg)

        # Stage 5: Regression & MITRE ATLAS Gate Compliance
        if fresh_sec_ev:
            # Prefer executed PASS/WARN/FAIL over NOT_RUN
            executed_ev = [e for e in fresh_sec_ev if e.status in ("PASS", "WARN", "FAIL")]
            primary_ev = executed_ev[0] if executed_ev else fresh_sec_ev[0]

            for m in primary_ev.atlas_mappings:
                tid = str(m.get("technique_id") or "")
                if tid:
                    atlas_map[tid] = m

            if primary_ev.status in ("NOT_RUN", "INCONCLUSIVE"):
                msg = f"Gate evidence status is {primary_ev.status}; inconclusive/not-run evidence cannot pass admission."
                stages.append(
                    PipelineCheckpoint(
                        stage_id="regression_atlas_gate",
                        label="Regression & ATLAS Gate",
                        status=CheckStatus.FAIL.value,
                        detail=msg,
                        evidence_ref=primary_ev.evidence_id,
                    )
                )
                blocking.append(msg)
            elif primary_ev.status == "FAIL":
                msg = f"Regression / CI gate FAILED: {primary_ev.summary}"
                stages.append(
                    PipelineCheckpoint(
                        stage_id="regression_atlas_gate",
                        label="Regression & ATLAS Gate",
                        status=CheckStatus.FAIL.value,
                        detail=msg,
                        evidence_ref=primary_ev.evidence_id,
                        atlas_techniques=list(atlas_map.keys()),
                    )
                )
                blocking.append(msg)
            elif primary_ev.status == "WARN" and not policy.allow_regression_warn:
                msg = f"Gate returned WARN and active policy forbids WARN admission: {primary_ev.summary}"
                stages.append(
                    PipelineCheckpoint(
                        stage_id="regression_atlas_gate",
                        label="Regression & ATLAS Gate",
                        status=CheckStatus.FAIL.value,
                        detail=msg,
                        evidence_ref=primary_ev.evidence_id,
                        atlas_techniques=list(atlas_map.keys()),
                    )
                )
                blocking.append(msg)
            else:
                # Threshold & ATLAS checks
                stage_failures: List[str] = []
                pgd_sem = primary_ev.metrics.get("semantic_consistency")
                if pgd_sem is not None and float(pgd_sem) < policy.min_pgd_semantic_consistency:
                    stage_failures.append(
                        f"PGD semantic consistency {float(pgd_sem):.2f}% < minimum {policy.min_pgd_semantic_consistency:.2f}%."
                    )
                fgsm_ret = primary_ev.metrics.get("fgsm_retention")
                if fgsm_ret is not None and float(fgsm_ret) < policy.min_fgsm_tag_retention:
                    stage_failures.append(
                        f"FGSM tag retention {float(fgsm_ret):.2f}% < minimum {policy.min_fgsm_tag_retention:.2f}%."
                    )
                if policy.require_atlas_coverage and not atlas_map:
                    stage_failures.append("Required MITRE ATLAS technique mappings are missing from gate evidence.")

                if stage_failures:
                    msg = " ".join(stage_failures)
                    stages.append(
                        PipelineCheckpoint(
                            stage_id="regression_atlas_gate",
                            label="Regression & ATLAS Gate",
                            status=CheckStatus.FAIL.value,
                            detail=msg,
                            evidence_ref=primary_ev.evidence_id,
                            atlas_techniques=list(atlas_map.keys()),
                        )
                    )
                    blocking.append(msg)
                else:
                    st_val = CheckStatus.WARN.value if primary_ev.status == "WARN" else CheckStatus.PASS.value
                    if st_val == CheckStatus.WARN.value:
                        warnings.append(f"Gate passed with warning: {primary_ev.summary}")
                    stages.append(
                        PipelineCheckpoint(
                            stage_id="regression_atlas_gate",
                            label="Regression & ATLAS Gate",
                            status=st_val,
                            detail=f"{primary_ev.summary} ({len(atlas_map)} ATLAS techniques mapped).",
                            evidence_ref=primary_ev.evidence_id,
                            atlas_techniques=list(atlas_map.keys()),
                        )
                    )
        else:
            stages.append(
                PipelineCheckpoint(
                    stage_id="regression_atlas_gate",
                    label="Regression & ATLAS Gate",
                    status=CheckStatus.FAIL.value if policy.require_regression_or_ci_evidence else CheckStatus.NOT_RUN.value,
                    detail="Cannot evaluate gate compliance without fresh hash-bound gate evidence.",
                )
            )

        # Stage 6: Red-Team & Gradient Masking Checks
        rt_ev = [e for e in matching_ev if e.source_module == "red_team_orchestrator"]
        gm_ev = [e for e in matching_ev if e.source_module == "gradient_masking"]
        rt_gm_fail: List[str] = []
        rt_gm_warn: List[str] = []
        rt_gm_notes: List[str] = []

        if rt_ev:
            latest_rt = rt_ev[0]
            matched_ids.append(latest_rt.evidence_id)
            for m in latest_rt.atlas_mappings:
                tid = str(m.get("technique_id") or "")
                if tid:
                    atlas_map.setdefault(tid, m)
            rt_fresh, rt_age_msg = self._is_evidence_fresh(latest_rt, policy.max_evidence_age_hours)
            if not rt_fresh:
                if policy.require_red_team_evidence:
                    rt_gm_fail.append(f"Red-Team evidence is stale: {rt_age_msg}")
                else:
                    rt_gm_warn.append(f"Optional Red-Team evidence is stale: {rt_age_msg}")
                    warnings.append(f"Red-Team evidence is stale: {rt_age_msg}")
            elif latest_rt.status == "FAIL":
                rt_gm_fail.append(f"Red-Team mission failed: {latest_rt.summary}")
            elif latest_rt.status in ("INCONCLUSIVE", "NOT_RUN"):
                if policy.require_red_team_evidence:
                    rt_gm_fail.append(f"Red-Team evidence is {latest_rt.status}; cannot satisfy required policy.")
                else:
                    rt_gm_warn.append(f"Red-Team evidence is {latest_rt.status}.")
            else:
                loss_rate = latest_rt.metrics.get("max_tag_loss_rate")
                if loss_rate is not None and float(loss_rate) > policy.max_red_team_tag_loss_rate:
                    rt_gm_fail.append(
                        f"Red-Team tag loss rate {float(loss_rate):.1f}% exceeds policy max {policy.max_red_team_tag_loss_rate:.1f}%."
                    )
                else:
                    rt_gm_notes.append(f"Red-Team={latest_rt.status}")
                    if latest_rt.status == "WARN":
                        rt_gm_warn.append(f"Red-Team warning: {latest_rt.summary}")
                        warnings.append(f"Red-Team warning: {latest_rt.summary}")
        elif policy.require_red_team_evidence:
            rt_gm_fail.append("Policy requires Adaptive Red-Team Orchestrator evidence.")
        else:
            # Surface un-matched (e.g. hash-mismatched / missing-hash) Red-Team evidence if present
            unmatched_rt = [e for e in all_ev if e.source_module == "red_team_orchestrator"]
            if unmatched_rt and unmatched_rt[0].status == "FAIL":
                rt_gm_fail.append(f"Red-Team evidence failed integrity/hash verification: {unmatched_rt[0].summary}")

        if gm_ev:
            latest_gm = gm_ev[0]
            matched_ids.append(latest_gm.evidence_id)
            if latest_gm.status == "WARN" and policy.reject_gradient_masking_warning:
                rt_gm_fail.append(f"Gradient Masking Detector flagged warning: {latest_gm.summary}")
            elif latest_gm.status == "FAIL":
                rt_gm_fail.append(f"Gradient Masking Detector failed: {latest_gm.summary}")
            elif latest_gm.status == "NOT_RUN" and not policy.allow_gradient_masking_not_run:
                rt_gm_fail.append("Policy requires executed Gradient Masking Diagnostics (NOT_RUN disallowed).")
            else:
                rt_gm_notes.append(f"GradientMasking={latest_gm.status}")
                if latest_gm.status == "NOT_RUN":
                    rt_gm_warn.append("Gradient masking diagnostic was NOT_RUN.")
        elif not policy.allow_gradient_masking_not_run:
            rt_gm_fail.append("Gradient Masking evidence missing and NOT_RUN is disallowed by policy.")

        if rt_gm_fail:
            msg = " ".join(rt_gm_fail)
            stages.append(
                PipelineCheckpoint(
                    stage_id="red_team_and_masking",
                    label="Red-Team & Masking Checks",
                    status=CheckStatus.FAIL.value,
                    detail=msg,
                    atlas_techniques=list(atlas_map.keys()),
                )
            )
            blocking.append(msg)
        elif rt_gm_warn and not rt_gm_notes:
            stages.append(
                PipelineCheckpoint(
                    stage_id="red_team_and_masking",
                    label="Red-Team & Masking Checks",
                    status=CheckStatus.NOT_RUN.value,
                    detail="Optional Red-Team / Gradient Masking evidence not attached.",
                )
            )
        else:
            detail_msg = ", ".join(rt_gm_notes) if rt_gm_notes else "Optional checks clear (not required by active policy)."
            stg_status = (
                CheckStatus.WARN.value
                if (rt_gm_notes and rt_gm_warn)
                else (CheckStatus.PASS.value if rt_gm_notes else CheckStatus.NOT_RUN.value)
            )
            stages.append(
                PipelineCheckpoint(
                    stage_id="red_team_and_masking",
                    label="Red-Team & Masking Checks",
                    status=stg_status,
                    detail=detail_msg,
                    atlas_techniques=list(atlas_map.keys()),
                )
            )

        eligible = len(blocking) == 0
        overall = CheckStatus.FAIL.value if not eligible else (CheckStatus.WARN.value if warnings else CheckStatus.PASS.value)
        summary = (
            f"Eligible for Security Passport ({overall})."
            if eligible
            else f"Admission blocked ({len(blocking)} failing check(s)): {blocking[0]}"
        )

        return PolicyEvaluationResult(
            model_id=model.model_id,
            model_version=model.version,
            checkpoint_sha256=model.sha256,
            policy_id=policy.policy_id,
            eligible_for_passport=eligible,
            overall_status=overall,
            summary=summary,
            stages=stages,
            blocking_reasons=blocking,
            warnings=warnings,
            matched_evidence_ids=list(dict.fromkeys(matched_ids)),
            atlas_techniques=list(atlas_map.values()),
        )

    # ------------------------------------------------------------------
    # 4. Digital Security Passport Lifecycle
    # ------------------------------------------------------------------
    def issue_passport(
        self,
        model_id: str,
        *,
        policy_id: Optional[str] = None,
        actor: str = "security_officer",
        auth_token: Optional[str] = None,
        ttl_hours: Optional[float] = None,
    ) -> SecurityPassport:
        """Issue a signed Digital Security Passport if and only if all mandatory checks pass."""
        verified_actor = self._authorize_privileged(
            operation="issue_passport",
            required_roles=PRIVILEGED_PASSPORT_ROLES,
            auth_token=auth_token,
            fallback_actor=actor,
            model_id=model_id,
        )
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        evaluation = self.evaluate_policy(model_id, policy_id=policy_id, verify_disk_integrity=True)
        model = self.store.get_model(model_id) or model
        if not evaluation.eligible_for_passport:
            model.status = (
                ModelStatus.QUARANTINED.value
                if model.status == ModelStatus.QUARANTINED.value
                else ModelStatus.REJECTED.value
            )
            model.updated_at = utc_now_iso()
            self.store.save_model(model)
            self._record_event(
                event_type="PASSPORT_ISSUANCE_DENIED",
                severity="HIGH",
                actor=verified_actor,
                model_id=model_id,
                verdict=AdmissionVerdict.DENY.value,
                reason=evaluation.summary,
                atlas_techniques=[t.get("technique_id", "") for t in evaluation.atlas_techniques if t.get("technique_id")],
                details={"blocking_reasons": evaluation.blocking_reasons},
            )
            raise PassportLifecycleError(evaluation.summary)

        policy = self.store.get_policy(policy_id)
        effective_ttl = float(ttl_hours if ttl_hours is not None else policy.passport_ttl_hours)
        issued_dt = parse_iso_utc(utc_now_iso())
        assert issued_dt is not None
        expires_dt = issued_dt + timedelta(hours=effective_ttl)

        # Supersede prior active passport if one exists
        if model.active_passport_id:
            prev = self.store.get_passport(model.active_passport_id)
            if prev and prev.status == PassportStatus.ACTIVE.value:
                prev.status = PassportStatus.REVOKED.value
                prev.revoked_at = issued_dt.isoformat()
                prev.revocation_reason = "Superseded by newly issued Security Passport."
                prev.revoked_by = verified_actor
                self.store.save_passport(prev)

        evidence_refs = []
        for eid in evaluation.matched_evidence_ids:
            ev = self.store.get_evidence(eid)
            if ev:
                evidence_refs.append(
                    {
                        "evidence_id": ev.evidence_id,
                        "source_module": ev.source_module,
                        "status": ev.status,
                        "checkpoint_sha256": ev.checkpoint_sha256,
                        "generated_at": ev.generated_at,
                    }
                )

        passport = SecurityPassport(
            passport_id=f"MSP-{model.sha256[:8].upper()}-{uuid.uuid4().hex[:6].upper()}",
            model_id=model.model_id,
            model_name=model.name,
            model_version=model.version,
            architecture=model.architecture,
            checkpoint_sha256=model.sha256,
            provenance=model.provenance,
            policy_id=policy.policy_id,
            policy_compliance={
                "overall_status": evaluation.overall_status,
                "stages": [s.to_dict() for s in evaluation.stages],
                "warnings": evaluation.warnings,
                "atlas_release": ATLAS_RELEASE,
            },
            evidence_refs=evidence_refs,
            atlas_techniques=evaluation.atlas_techniques,
            status=PassportStatus.ACTIVE.value,
            issued_at=issued_dt.isoformat(),
            expires_at=expires_dt.isoformat(),
            issued_by=verified_actor,
            limitations=[
                "A Security Passport certifies verified artifact identity, static safety, and bound test evidence under the configured policy; it does NOT guarantee robustness against unseen or adaptive attacks."
            ],
        )
        passport.signature_digest = self._sign_passport(passport)
        self.store.save_passport(passport)

        model.status = ModelStatus.APPROVED.value
        model.active_passport_id = passport.passport_id
        model.quarantine_reason = None
        model.updated_at = issued_dt.isoformat()
        self.store.save_model(model)

        self._record_event(
            event_type="PASSPORT_ISSUED",
            severity="INFO",
            actor=verified_actor,
            model_id=model.model_id,
            passport_id=passport.passport_id,
            verdict=AdmissionVerdict.ADMIT.value,
            reason=f"Issued Security Passport {passport.passport_id} valid until {passport.expires_at}.",
            atlas_techniques=[t.get("technique_id", "") for t in evaluation.atlas_techniques if t.get("technique_id")],
            details={"policy_id": policy.policy_id, "sha256": model.sha256},
        )
        return passport

    def verify_passport(
        self,
        passport_id: str,
        *,
        verify_disk_integrity: bool = True,
    ) -> Tuple[bool, str, Optional[SecurityPassport]]:
        """Verify passport signature, lifecycle status, expiry, and bound checkpoint integrity."""
        passport = self.store.get_passport(passport_id)
        if passport is None:
            return False, f"Security Passport '{passport_id}' does not exist.", None

        if not self._verify_passport_signature(passport):
            return False, f"Passport '{passport_id}' signature digest verification FAILED (possible tampering).", passport

        if passport.status == PassportStatus.REVOKED.value:
            return False, f"Passport '{passport_id}' was REVOKED ({passport.revocation_reason or 'no reason recorded'}).", passport

        if passport.status != PassportStatus.ACTIVE.value:
            return False, f"Passport '{passport_id}' status is {passport.status}.", passport

        now_dt = parse_iso_utc(utc_now_iso())
        exp_dt = parse_iso_utc(passport.expires_at)
        assert now_dt is not None
        if exp_dt is None or now_dt >= exp_dt:
            passport.status = PassportStatus.EXPIRED.value
            self.store.save_passport(passport)
            model = self.store.get_model(passport.model_id)
            if model and model.active_passport_id == passport.passport_id and model.status == ModelStatus.APPROVED.value:
                model.status = ModelStatus.EXPIRED.value
                model.updated_at = now_dt.isoformat()
                self.store.save_model(model)
            self._record_event(
                event_type="PASSPORT_EXPIRED",
                severity="WARN",
                actor="passport_verifier",
                model_id=passport.model_id,
                passport_id=passport.passport_id,
                verdict=AdmissionVerdict.DENY.value,
                reason=f"Passport '{passport.passport_id}' expired at {passport.expires_at}.",
            )
            return False, f"Passport '{passport_id}' expired at {passport.expires_at}.", passport

        model = self.store.get_model(passport.model_id)
        if model is None:
            return False, f"Registered model '{passport.model_id}' for passport '{passport_id}' is missing.", passport

        if model.status == ModelStatus.QUARANTINED.value:
            return False, f"Model '{model.model_id}' is QUARANTINED: {model.quarantine_reason}", passport

        if model.sha256.lower() != passport.checkpoint_sha256.lower():
            return False, "Model SHA-256 no longer matches passport fingerprint.", passport

        if verify_disk_integrity:
            ok_int, int_msg, _ = self.verify_model_integrity(model.model_id, actor="passport_verifier")
            if not ok_int:
                return False, f"Disk integrity check failed: {int_msg}", self.store.get_passport(passport_id)

        return True, f"Passport '{passport_id}' verified ACTIVE for {model.name} v{model.version}.", passport

    def revoke_passport(
        self,
        passport_id: str,
        *,
        reason: str,
        actor: str = "security_officer",
        auth_token: Optional[str] = None,
    ) -> SecurityPassport:
        passport = self.store.get_passport(passport_id)
        if passport is None:
            raise KeyError(f"Unknown passport_id: {passport_id}")
        verified_actor = self._authorize_privileged(
            operation="revoke_passport",
            required_roles=PRIVILEGED_GOVERNANCE_ROLES,
            auth_token=auth_token,
            fallback_actor=actor,
            model_id=passport.model_id,
        )
        if not reason.strip():
            raise ValueError("Revocation reason must be provided.")

        now = utc_now_iso()
        passport.status = PassportStatus.REVOKED.value
        passport.revoked_at = now
        passport.revocation_reason = reason.strip()
        passport.revoked_by = verified_actor
        self.store.save_passport(passport)

        model = self.store.get_model(passport.model_id)
        if model and model.active_passport_id == passport.passport_id and model.status != ModelStatus.QUARANTINED.value:
            model.status = ModelStatus.REVOKED.value
            model.updated_at = now
            self.store.save_model(model)

        self._record_event(
            event_type="PASSPORT_REVOKED",
            severity="HIGH",
            actor=verified_actor,
            model_id=passport.model_id,
            passport_id=passport.passport_id,
            verdict=AdmissionVerdict.DENY.value,
            reason=reason.strip(),
            atlas_techniques=["AML.T0018"],
        )
        return passport

    def _apply_quarantine(
        self,
        model_id: str,
        *,
        reason: str,
        actor: str,
    ) -> ModelRecord:
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        now = utc_now_iso()
        model.status = ModelStatus.QUARANTINED.value
        model.quarantine_reason = reason.strip() or "Quarantined by Blue Team security monitor."
        model.updated_at = now
        self.store.save_model(model)

        if model.active_passport_id:
            passport = self.store.get_passport(model.active_passport_id)
            if passport and passport.status == PassportStatus.ACTIVE.value:
                passport.status = PassportStatus.REVOKED.value
                passport.revoked_at = now
                passport.revocation_reason = f"Model quarantined: {model.quarantine_reason}"
                passport.revoked_by = actor
                self.store.save_passport(passport)

        self._record_event(
            event_type="MODEL_QUARANTINED",
            severity="CRITICAL",
            actor=actor,
            model_id=model_id,
            passport_id=model.active_passport_id,
            verdict=AdmissionVerdict.QUARANTINE.value,
            reason=model.quarantine_reason,
            atlas_techniques=["AML.T0010", "AML.T0018"],
        )
        return model

    def quarantine_model(
        self,
        model_id: str,
        *,
        reason: str,
        actor: str = "security_officer",
        auth_token: Optional[str] = None,
    ) -> ModelRecord:
        verified_actor = self._authorize_privileged(
            operation="quarantine_model",
            required_roles=PRIVILEGED_GOVERNANCE_ROLES,
            auth_token=auth_token,
            fallback_actor=actor,
            model_id=model_id,
        )
        return self._apply_quarantine(model_id, reason=reason, actor=verified_actor)

    def renew_passport(
        self,
        passport_id: str,
        *,
        actor: str = "security_officer",
        auth_token: Optional[str] = None,
        ttl_hours: Optional[float] = None,
    ) -> SecurityPassport:
        passport = self.store.get_passport(passport_id)
        if passport is None:
            raise KeyError(f"Unknown passport_id: {passport_id}")
        verified_actor = self._authorize_privileged(
            operation="renew_passport",
            required_roles=PRIVILEGED_PASSPORT_ROLES,
            auth_token=auth_token,
            fallback_actor=actor,
            model_id=passport.model_id,
        )
        if passport.status == PassportStatus.REVOKED.value:
            raise PassportLifecycleError("Revoked passports cannot be renewed; run authorized review and re-issue.")

        evaluation = self.evaluate_policy(passport.model_id, policy_id=passport.policy_id, verify_disk_integrity=True)
        if not evaluation.eligible_for_passport:
            raise PassportLifecycleError(f"Passport renewal denied: {evaluation.summary}")

        policy = self.store.get_policy(passport.policy_id)
        effective_ttl = float(ttl_hours if ttl_hours is not None else policy.passport_ttl_hours)
        now_dt = parse_iso_utc(utc_now_iso())
        assert now_dt is not None
        exp_dt = now_dt + timedelta(hours=effective_ttl)

        passport.status = PassportStatus.ACTIVE.value
        passport.issued_at = now_dt.isoformat()
        passport.expires_at = exp_dt.isoformat()
        passport.renewal_count += 1
        passport.policy_compliance = {
            "overall_status": evaluation.overall_status,
            "stages": [s.to_dict() for s in evaluation.stages],
            "warnings": evaluation.warnings,
            "atlas_release": ATLAS_RELEASE,
        }
        passport.signature_digest = self._sign_passport(passport)
        self.store.save_passport(passport)

        model = self.store.get_model(passport.model_id)
        if model:
            model.status = ModelStatus.APPROVED.value
            model.updated_at = now_dt.isoformat()
            self.store.save_model(model)

        self._record_event(
            event_type="PASSPORT_RENEWED",
            severity="INFO",
            actor=verified_actor,
            model_id=passport.model_id,
            passport_id=passport.passport_id,
            verdict=AdmissionVerdict.ADMIT.value,
            reason=f"Renewed passport {passport.passport_id} (renewal #{passport.renewal_count}) until {passport.expires_at}.",
        )
        return passport

    def review_and_reverify_model(
        self,
        model_id: str,
        *,
        reviewer: str,
        review_notes: str,
        auth_token: Optional[str] = None,
        issue_new_passport: bool = True,
        policy_id: Optional[str] = None,
    ) -> Tuple[ModelRecord, PolicyEvaluationResult, Optional[SecurityPassport]]:
        """
        Authorized human-in-the-loop review and reverification workflow.

        Requires SECURITY_OFFICER or ADMIN backend authorization when auth_token or strict_auth is active.
        """
        verified_reviewer = self._authorize_privileged(
            operation="review_and_reverify_model",
            required_roles=PRIVILEGED_GOVERNANCE_ROLES,
            auth_token=auth_token,
            fallback_actor=reviewer,
            model_id=model_id,
        )
        model = self.store.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        if not reviewer.strip() or not review_notes.strip():
            raise ValueError("Authorized review requires both reviewer identity and review notes.")

        ckpt_path = Path(model.checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Cannot reverify missing checkpoint: {ckpt_path}")

        safety = inspect_checkpoint_safety(ckpt_path)
        if not safety.safe:
            raise PassportLifecycleError(
                "Reverification failed static safety check: " + "; ".join(safety.errors)
            )
        if safety.sha256.lower() != model.sha256.lower():
            raise PassportLifecycleError(
                f"Reverification rejected: disk SHA-256 ({safety.sha256[:12]}...) still does not match "
                f"registered SHA-256 ({model.sha256[:12]}...). Restore the original artifact or register a new version."
            )

        # Clear quarantine ONLY after static safety and SHA-256 match succeeded
        model.static_safety = safety.to_dict()
        model.quarantine_reason = None
        model.status = ModelStatus.REGISTERED.value
        model.updated_at = utc_now_iso()
        self.store.save_model(model)

        self._record_event(
            event_type="AUTHORIZED_REVIEW_REVERIFIED",
            severity="INFO",
            actor=verified_reviewer,
            model_id=model_id,
            reason=f"Authorized review passed SHA-256 & static safety: {review_notes}",
            details={"sha256": safety.sha256},
        )

        evaluation = self.evaluate_policy(model_id, policy_id=policy_id, verify_disk_integrity=True)
        passport: Optional[SecurityPassport] = None
        if issue_new_passport and evaluation.eligible_for_passport:
            passport = self.issue_passport(
                model_id,
                policy_id=policy_id,
                actor=verified_reviewer,
                auth_token=auth_token,
            )
            model = self.store.get_model(model_id) or model

        return model, evaluation, passport

    def update_policy(
        self,
        policy: AdmissionPolicy,
        *,
        actor: str = "security_officer",
        auth_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Update active Zero-Trust policy and immediately re-verify approved models.

        Models that fail the tightened policy lose active admission until remediated.
        """
        verified_actor = self._authorize_privileged(
            operation="update_policy",
            required_roles=PRIVILEGED_GOVERNANCE_ROLES,
            auth_token=auth_token,
            fallback_actor=actor,
        )
        policy.updated_at = utc_now_iso()
        self.store.save_policy(policy, set_active=True)
        self._record_event(
            event_type="POLICY_UPDATED",
            severity="INFO",
            actor=verified_actor,
            reason=f"Updated active admission policy '{policy.policy_id}'.",
            details=policy.to_dict(),
        )

        reverified: List[str] = []
        passed: List[str] = []
        demoted: List[str] = []
        for model in self.store.list_models():
            if model.status != ModelStatus.APPROVED.value:
                continue
            reverified.append(model.model_id)
            ev = self.evaluate_policy(model.model_id, policy_id=policy.policy_id, verify_disk_integrity=False)
            if ev.eligible_for_passport:
                passed.append(model.model_id)
                continue
            demoted.append(model.model_id)
            now = utc_now_iso()
            model.status = ModelStatus.REJECTED.value
            model.updated_at = now
            self.store.save_model(model)
            if model.active_passport_id:
                p = self.store.get_passport(model.active_passport_id)
                if p and p.status == PassportStatus.ACTIVE.value:
                    p.status = PassportStatus.SUSPENDED.value
                    p.revoked_at = now
                    p.revocation_reason = f"Suspended after policy '{policy.policy_id}' update: {ev.summary}"
                    p.revoked_by = verified_actor
                    self.store.save_passport(p)
            self._record_event(
                event_type="POLICY_REVERIFICATION_FAILED",
                severity="HIGH",
                actor="policy_reverifier",
                model_id=model.model_id,
                passport_id=model.active_passport_id,
                verdict=AdmissionVerdict.DENY.value,
                reason=ev.summary,
                details={"policy_id": policy.policy_id, "blocking_reasons": ev.blocking_reasons},
            )

        return {
            "policy_id": policy.policy_id,
            "reverified": reverified,
            "passed": passed,
            "demoted": demoted,
        }

    # ------------------------------------------------------------------
    # 5. Mandatory Admission Gateway Enforcement
    # ------------------------------------------------------------------
    def authorize_inference(
        self,
        *,
        model_id: Optional[str] = None,
        checkpoint_path: Optional[str | Path] = None,
        operation: str = "protected_inference",
        actor: str = "inference_service",
        target_environment: str = "production",
    ) -> AdmissionDecision:
        """
        Enforce Zero-Trust admission before allowing model loading or inference.

        Never allows unapproved, tampered, revoked, expired, quarantined, or missing-evidence models.
        """
        decision_id = f"dec-{uuid.uuid4().hex[:10]}"
        model: Optional[ModelRecord] = None
        if model_id:
            model = self.store.get_model(model_id)
        elif checkpoint_path:
            matches = self.store.find_models_by_checkpoint_path(checkpoint_path)
            # Prefer approved model if multiple versions reference same path
            approved = [m for m in matches if m.status == ModelStatus.APPROVED.value]
            model = approved[0] if approved else (matches[0] if matches else None)

        if model is None:
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=AdmissionVerdict.DENY.value,
                model_id=model_id or "unregistered",
                model_version=None,
                checkpoint_sha256=None,
                passport_id=None,
                passport_status=None,
                operation=operation,
                reason="Model is not registered in the Blue Team Model Registry (Zero-Trust default deny).",
                checks=[{"check": "registry_lookup", "status": "FAIL"}],
                atlas_techniques=["AML.T0010"],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="HIGH",
                actor=actor,
                model_id=decision.model_id,
                verdict=decision.verdict,
                reason=decision.reason,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation, "checkpoint_path": str(checkpoint_path or "")},
            )
            return decision

        checks: List[Dict[str, Any]] = [{"check": "registry_lookup", "status": "PASS"}]

        if target_environment == "production" and (model.is_demo_artifact or model.deployment_tier != "production"):
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=AdmissionVerdict.DENY.value,
                model_id=model.model_id,
                model_version=model.version,
                checkpoint_sha256=model.sha256,
                passport_id=model.active_passport_id,
                passport_status="SANDBOX_ISOLATED",
                operation=operation,
                reason=(
                    f"Controlled research/demo artifact (tier={model.deployment_tier}) "
                    "is blocked from protected production inference."
                ),
                checks=checks + [{"check": "environment_separation", "status": "FAIL"}],
                atlas_techniques=["AML.T0010"],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="HIGH",
                actor=actor,
                model_id=model.model_id,
                passport_id=model.active_passport_id,
                verdict=decision.verdict,
                reason=decision.reason,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation, "target_environment": target_environment},
            )
            return decision

        if model.status == ModelStatus.QUARANTINED.value:
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=AdmissionVerdict.QUARANTINE.value,
                model_id=model.model_id,
                model_version=model.version,
                checkpoint_sha256=model.sha256,
                passport_id=model.active_passport_id,
                passport_status="QUARANTINED",
                operation=operation,
                reason=f"Model is QUARANTINED: {model.quarantine_reason or 'Blocked by security policy.'}",
                checks=checks + [{"check": "quarantine_status", "status": "FAIL"}],
                atlas_techniques=["AML.T0010", "AML.T0018"],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="CRITICAL",
                actor=actor,
                model_id=model.model_id,
                passport_id=model.active_passport_id,
                verdict=decision.verdict,
                reason=decision.reason,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation},
            )
            return decision

        if not model.active_passport_id:
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=AdmissionVerdict.DENY.value,
                model_id=model.model_id,
                model_version=model.version,
                checkpoint_sha256=model.sha256,
                passport_id=None,
                passport_status="NONE",
                operation=operation,
                reason=f"Model '{model.model_id}' has no active Security Passport (status={model.status}).",
                checks=checks + [{"check": "passport_present", "status": "FAIL"}],
                atlas_techniques=["AML.T0010"],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="HIGH",
                actor=actor,
                model_id=model.model_id,
                verdict=decision.verdict,
                reason=decision.reason,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation},
            )
            return decision

        valid_passport, pass_msg, passport = self.verify_passport(
            model.active_passport_id, verify_disk_integrity=True
        )
        refreshed_model = self.store.get_model(model.model_id) or model
        if not valid_passport:
            verdict = (
                AdmissionVerdict.QUARANTINE.value
                if refreshed_model.status == ModelStatus.QUARANTINED.value
                else AdmissionVerdict.DENY.value
            )
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=verdict,
                model_id=refreshed_model.model_id,
                model_version=refreshed_model.version,
                checkpoint_sha256=refreshed_model.sha256,
                passport_id=model.active_passport_id,
                passport_status=passport.status if passport else "INVALID",
                operation=operation,
                reason=pass_msg,
                checks=checks + [{"check": "passport_and_integrity", "status": "FAIL"}],
                atlas_techniques=["AML.T0010", "AML.T0018"],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="CRITICAL" if verdict == AdmissionVerdict.QUARANTINE.value else "HIGH",
                actor=actor,
                model_id=refreshed_model.model_id,
                passport_id=model.active_passport_id,
                verdict=verdict,
                reason=pass_msg,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation},
            )
            return decision

        assert passport is not None
        policy_eval = self.evaluate_policy(
            refreshed_model.model_id,
            policy_id=passport.policy_id,
            verify_disk_integrity=False,  # already verified on disk inside verify_passport
        )
        if not policy_eval.eligible_for_passport:
            decision = AdmissionDecision(
                decision_id=decision_id,
                allowed=False,
                verdict=AdmissionVerdict.DENY.value,
                model_id=refreshed_model.model_id,
                model_version=refreshed_model.version,
                checkpoint_sha256=refreshed_model.sha256,
                passport_id=passport.passport_id,
                passport_status=passport.status,
                operation=operation,
                reason=f"Policy compliance check failed at admission time: {policy_eval.summary}",
                checks=checks + [s.to_dict() for s in policy_eval.stages],
                atlas_techniques=[t.get("technique_id", "") for t in policy_eval.atlas_techniques if t.get("technique_id")],
            )
            self._record_event(
                event_type="ADMISSION_DENIED",
                severity="HIGH",
                actor=actor,
                model_id=refreshed_model.model_id,
                passport_id=passport.passport_id,
                verdict=AdmissionVerdict.DENY.value,
                reason=decision.reason,
                atlas_techniques=decision.atlas_techniques,
                details={"operation": operation},
            )
            return decision

        atlas_ids = [t.get("technique_id", "") for t in passport.atlas_techniques if t.get("technique_id")]
        decision = AdmissionDecision(
            decision_id=decision_id,
            allowed=True,
            verdict=AdmissionVerdict.ADMIT.value,
            model_id=refreshed_model.model_id,
            model_version=refreshed_model.version,
            checkpoint_sha256=refreshed_model.sha256,
            passport_id=passport.passport_id,
            passport_status=passport.status,
            operation=operation,
            reason=f"ADMITTED: {refreshed_model.name} v{refreshed_model.version} verified with passport {passport.passport_id}.",
            checks=checks + [s.to_dict() for s in policy_eval.stages],
            atlas_techniques=atlas_ids,
        )
        self._record_event(
            event_type="ADMISSION_ALLOWED",
            severity="INFO",
            actor=actor,
            model_id=refreshed_model.model_id,
            passport_id=passport.passport_id,
            verdict=AdmissionVerdict.ADMIT.value,
            reason=decision.reason,
            atlas_techniques=atlas_ids,
            details={"operation": operation, "decision_id": decision_id},
        )
        return decision

    def run_protected_inference(
        self,
        *,
        model_id: str,
        image: Any,
        actor: str = "protected_gateway_client",
        target_environment: str = "production",
        inference_fn: Optional[Callable[[ModelRecord, Any], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Execute protected inference ONLY after AdmissionGateway approval.

        If inference_fn is omitted, loads and runs the real RAM++ model (or raises
        AdmissionDeniedError before touching torch.load if admission fails).
        """
        decision = self.authorize_inference(
            model_id=model_id,
            operation="protected_inference",
            actor=actor,
            target_environment=target_environment,
        )
        if not decision.allowed:
            raise AdmissionDeniedError(decision)

        model_record = self.store.get_model(model_id)
        assert model_record is not None

        t0 = time.perf_counter()
        if inference_fn is not None:
            output = inference_fn(model_record, image)
        else:
            output = _execute_rampp_inference(model_record, image)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "admission": decision.to_dict(),
            "model_id": model_record.model_id,
            "model_version": model_record.version,
            "checkpoint_sha256": model_record.sha256,
            "passport_id": decision.passport_id,
            "latency_ms": round(latency_ms, 2),
            "output": output,
            "integration_context": self.get_admission_context(model_record.model_id),
        }

    # ------------------------------------------------------------------
    # 6. Future Blue Team Integration Contract
    # ------------------------------------------------------------------
    def get_admission_context(self, model_id: str) -> Dict[str, Any]:
        """
        Expose approved model identity, passport status, admission state, and recent
        structured security events for upcoming Blue Team modules:
          - Semantic Security Firewall
          - AI Incident Containment & Intelligent Recovery
          - Cryptographically Verified AI Predictions
        """
        model = self.store.get_model(model_id)
        if model is None:
            return {
                "registered": False,
                "model_id": model_id,
                "admitted": False,
                "passport": None,
                "recent_events": [],
            }
        passport = self.store.get_passport(model.active_passport_id) if model.active_passport_id else None
        events = [e.to_dict() for e in self.store.list_events(model_id=model_id, limit=10)]
        admitted = (
            model.status == ModelStatus.APPROVED.value
            and passport is not None
            and passport.status == PassportStatus.ACTIVE.value
        )
        return {
            "schema_version": "1.0",
            "registered": True,
            "admitted": admitted,
            "model_identity": {
                "model_id": model.model_id,
                "name": model.name,
                "version": model.version,
                "architecture": model.architecture,
                "checkpoint_sha256": model.sha256,
                "status": model.status,
                "provenance": model.provenance,
            },
            "passport": {
                "passport_id": passport.passport_id,
                "status": passport.status,
                "issued_at": passport.issued_at,
                "expires_at": passport.expires_at,
                "signature_digest": passport.signature_digest,
                "policy_id": passport.policy_id,
                "atlas_techniques": [t.get("technique_id") for t in passport.atlas_techniques if t.get("technique_id")],
            }
            if passport
            else None,
            "recent_events": events,
            "downstream_hooks": {
                "semantic_security_firewall": {
                    "target_model_id": model.model_id,
                    "allow_inference": admitted,
                    "checkpoint_sha256": model.sha256,
                },
                "incident_containment_recovery": {
                    "quarantined": model.status == ModelStatus.QUARANTINED.value,
                    "quarantine_reason": model.quarantine_reason,
                },
                "cryptographically_verified_predictions": {
                    "passport_id": passport.passport_id if passport else None,
                    "passport_digest": passport.signature_digest if passport else None,
                    "checkpoint_sha256": model.sha256,
                },
            },
        }


def _execute_rampp_inference(model_record: ModelRecord, image: Any) -> Dict[str, Any]:
    """Execute genuine RAM++ inference on a PIL image or tensor using verified checkpoint."""
    import torch
    from PIL import Image as PILImage

    from model.ram_loader import load_ram_model

    model, preprocess, device = load_ram_model(checkpoint_path=model_record.checkpoint_path)
    if isinstance(image, PILImage.Image):
        tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    elif isinstance(image, torch.Tensor):
        tensor = image.to(device)
    else:
        raise TypeError(f"Unsupported image type for RAM++ inference: {type(image).__name__}")

    from ram import inference

    tags_en, tags_cn = inference.inference_ram(tensor, model)
    parsed_tags = [t.strip() for t in str(tags_en).split("|") if t.strip()]
    return {
        "tags": parsed_tags,
        "raw_tags_en": str(tags_en),
        "raw_tags_cn": str(tags_cn),
        "device": str(device),
    }
