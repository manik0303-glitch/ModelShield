"""Bind genuine security evidence from existing ModelShield modules to registered checkpoints."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from blue_team.models import CheckStatus, ModelRecord, SecurityEvidenceRecord, utc_now_iso
from evaluation.atlas_mapping import ATLAS_REGISTRY, ATLAS_RELEASE


def _atlas_entry_from_key(test_key: str, status: str = "PASS", evidence: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    mapping = ATLAS_REGISTRY.get(test_key)
    if mapping is None:
        return None
    return {
        "test_key": mapping.test_key,
        "technique_id": mapping.technique_id,
        "technique_name": mapping.technique_name,
        "parent_id": mapping.parent_id,
        "role": mapping.role,
        "status": status,
        "evidence": evidence or {},
        "limitations": mapping.limitations,
    }


def build_static_safety_evidence(model: ModelRecord) -> SecurityEvidenceRecord:
    """Create a bound SecurityEvidenceRecord from a ModelRecord's static safety scan."""
    safety = model.static_safety or {}
    is_safe = bool(safety.get("safe", False))
    sha = str(safety.get("sha256") or "")
    hash_matches = bool(sha and sha == model.sha256)
    status = CheckStatus.PASS.value if (is_safe and hash_matches) else CheckStatus.FAIL.value
    atlas = []
    prov_entry = _atlas_entry_from_key(
        "checkpoint_provenance",
        status=status,
        evidence={"checkpoint_sha256": sha, "format_type": safety.get("format_type")},
    )
    if prov_entry:
        atlas.append(prov_entry)
    integ_entry = _atlas_entry_from_key(
        "model_integrity",
        status=status,
        evidence={
            "blocked_globals": safety.get("blocked_globals", []),
            "pickle_ops_scanned": safety.get("pickle_ops_scanned", 0),
        },
    )
    if integ_entry:
        atlas.append(integ_entry)

    summary = (
        f"Static safety inspection passed ({safety.get('format_type', 'unknown')}, "
        f"{safety.get('pickle_ops_scanned', 0)} pickle ops scanned)."
        if status == CheckStatus.PASS.value
        else "; ".join(safety.get("errors") or ["Static safety or SHA-256 verification failed."])
    )
    return SecurityEvidenceRecord(
        evidence_id=f"ev-static-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=model.sha256,
        source_module="static_safety",
        status=status,
        summary=summary,
        metrics={
            "file_size_bytes": safety.get("file_size_bytes", 0),
            "pickle_ops_scanned": safety.get("pickle_ops_scanned", 0),
            "blocked_globals_count": len(safety.get("blocked_globals", [])),
        },
        atlas_mappings=atlas,
        evaluation_config={"format_type": safety.get("format_type"), "non_executing": True},
        limitations=[
            "Static inspection validates container/pickle opcodes and SHA-256 identity; it does not evaluate model accuracy or adversarial robustness."
        ],
        source_ref=model.checkpoint_path,
        generated_at=str(safety.get("scanned_at") or utc_now_iso()),
    )


def bind_ci_gate_evidence(
    model: ModelRecord,
    evidence_payload: Mapping[str, Any],
    *,
    source_ref: Optional[str] = None,
) -> SecurityEvidenceRecord:
    """Bind output from evaluation.ci_gate (rampp_gate_evidence.json) to a ModelRecord."""
    candidate_info = dict(evidence_payload.get("candidate") or {})
    run_info = dict(evidence_payload.get("run") or {})
    verdict_info = dict(evidence_payload.get("verdict") or {})
    atlas_info = dict(evidence_payload.get("atlas") or {})
    gate_info = dict(evidence_payload.get("gate") or {})
    snapshot_meta = dict((candidate_info.get("snapshot") or {}).get("metadata") or {})
    snapshot_metrics = dict((candidate_info.get("snapshot") or {}).get("metrics") or {})
    extra_meta = dict(snapshot_meta.get("extra") or {})

    ev_sha = str(
        candidate_info.get("checkpoint_sha256")
        or extra_meta.get("checkpoint_sha256")
        or ""
    ).strip().lower()

    run_status = str(run_info.get("status", "UNKNOWN")).upper()
    raw_gate = str(verdict_info.get("gate") or gate_info.get("verdict") or "NOT_RUN").upper()
    if run_status == "NOT_RUN" or raw_gate == "NOT_RUN":
        status = CheckStatus.NOT_RUN.value
    elif raw_gate in (CheckStatus.PASS.value, CheckStatus.WARN.value, CheckStatus.FAIL.value):
        status = raw_gate
    else:
        status = CheckStatus.INCONCLUSIVE.value if hasattr(CheckStatus, "INCONCLUSIVE") else "INCONCLUSIVE"

    if not ev_sha:
        status = CheckStatus.FAIL.value
        summary = "CI gate evidence is missing candidate checkpoint_sha256; cannot bind safely."
    elif ev_sha != model.sha256.lower():
        status = CheckStatus.FAIL.value
        summary = (
            f"CI gate evidence checkpoint SHA-256 ({ev_sha[:12]}...) does not match "
            f"registered model SHA-256 ({model.sha256[:12]}...)."
        )
    else:
        summary = str(gate_info.get("summary") or f"CI gate verdict: {status} (mode={run_info.get('mode', 'unknown')}).")

    techniques = []
    for tech in atlas_info.get("techniques", []) or []:
        if isinstance(tech, dict):
            techniques.append(
                {
                    "technique_id": tech.get("technique_id"),
                    "technique_name": tech.get("technique_name"),
                    "parent_id": tech.get("parent_id"),
                    "role": tech.get("role"),
                    "tests": list(tech.get("tests", [])),
                    "status": tech.get("status", "NOT_RUN"),
                    "evidence": tech.get("evidence", {}),
                    "limitations": tech.get("limitations", ""),
                }
            )

    fgsm_metrics = extra_meta.get("fgsm_metrics", {})
    pgd_metrics = extra_meta.get("pgd_metrics", {})
    metrics = {
        "semantic_consistency": snapshot_metrics.get("semantic_consistency"),
        "mean_jaccard_similarity": snapshot_metrics.get("mean_jaccard_similarity"),
        "tag_retention_rate": snapshot_metrics.get("tag_retention_rate"),
        "fgsm_retention": fgsm_metrics.get("retention") if isinstance(fgsm_metrics, dict) else None,
        "fgsm_jaccard": fgsm_metrics.get("jaccard") if isinstance(fgsm_metrics, dict) else None,
        "pgd_retention": pgd_metrics.get("retention") if isinstance(pgd_metrics, dict) else None,
        "pgd_jaccard": pgd_metrics.get("jaccard") if isinstance(pgd_metrics, dict) else None,
        "avg_tags_detected": snapshot_metrics.get("avg_tags_detected"),
        "atlas_coverage": atlas_info.get("coverage", {}),
    }

    return SecurityEvidenceRecord(
        evidence_id=f"ev-cigate-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=ev_sha or model.sha256,
        source_module="ci_gate",
        status=status,
        summary=summary,
        metrics=metrics,
        atlas_mappings=techniques,
        evaluation_config={
            "atlas_release": evidence_payload.get("atlas_release", ATLAS_RELEASE),
            "run_mode": run_info.get("mode"),
            "run_status": run_status,
            "epsilon": snapshot_meta.get("epsilon"),
            "pgd_steps": snapshot_meta.get("pgd_steps"),
            "num_samples": snapshot_meta.get("num_samples"),
            "dataset_sha256": extra_meta.get("dataset_sha256"),
        },
        limitations=[
            "CI gate evidence reflects only the configured benchmark subset, perturbation budget, and ATLAS mappings.",
        ],
        source_ref=source_ref,
        generated_at=str(evidence_payload.get("generated_at") or snapshot_meta.get("timestamp") or utc_now_iso()),
    )


def bind_baseline_provenance_evidence(
    model: ModelRecord,
    snapshot_payload: Mapping[str, Any],
    provenance_payload: Mapping[str, Any],
    *,
    source_ref: Optional[str] = None,
) -> SecurityEvidenceRecord:
    """Bind a verified CI baseline snapshot + provenance pair to a matching ModelRecord."""
    ev_sha = str(provenance_payload.get("checkpoint_sha256") or "").strip().lower()
    snap_meta = dict(snapshot_payload.get("metadata") or {})
    snap_extra = dict(snap_meta.get("extra") or {})
    snap_metrics = dict(snapshot_payload.get("metrics") or {})
    trust_flag = dict(snapshot_payload.get("trust_flag") or {})

    hash_ok = bool(ev_sha and ev_sha == model.sha256.lower())
    trust_ok = str(trust_flag.get("status", "")).upper() == "PASS"
    status = CheckStatus.PASS.value if (hash_ok and trust_ok) else CheckStatus.FAIL.value

    fgsm_metrics = snap_extra.get("fgsm_metrics", {})
    pgd_metrics = snap_extra.get("pgd_metrics", {})
    atlas = [
        item
        for item in (
            _atlas_entry_from_key("checkpoint_provenance", "PASS" if hash_ok else "FAIL", {"checkpoint_sha256": ev_sha}),
            _atlas_entry_from_key("model_integrity", "PASS" if trust_ok else "FAIL", {"trust_flag": trust_flag.get("status")}),
            _atlas_entry_from_key("fgsm_tag_suppression", "PASS" if fgsm_metrics else "NOT_RUN", fgsm_metrics),
            _atlas_entry_from_key("pgd_tag_suppression", "PASS" if pgd_metrics else "NOT_RUN", pgd_metrics),
            _atlas_entry_from_key("evasion_goal", "PASS" if snap_metrics else "NOT_RUN", {"semantic_consistency": snap_metrics.get("semantic_consistency")}),
        )
        if item is not None
    ]

    summary = (
        f"Verified baseline provenance & adversarial benchmark ({snap_meta.get('num_samples', 0)} samples, trust={trust_flag.get('status')})."
        if hash_ok
        else f"Baseline provenance SHA-256 mismatch ({ev_sha[:12]} vs {model.sha256[:12]})."
    )

    return SecurityEvidenceRecord(
        evidence_id=f"ev-baseline-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=ev_sha or model.sha256,
        source_module="regression_gate",
        status=status,
        summary=summary,
        metrics={
            "semantic_consistency": snap_metrics.get("semantic_consistency"),
            "mean_jaccard_similarity": snap_metrics.get("mean_jaccard_similarity"),
            "tag_retention_rate": snap_metrics.get("tag_retention_rate"),
            "fgsm_retention": fgsm_metrics.get("retention") if isinstance(fgsm_metrics, dict) else None,
            "pgd_retention": pgd_metrics.get("retention") if isinstance(pgd_metrics, dict) else None,
            "trust_flag": trust_flag.get("status"),
        },
        atlas_mappings=atlas,
        evaluation_config={
            "atlas_release": provenance_payload.get("atlas_release", ATLAS_RELEASE),
            "evaluation_mode": provenance_payload.get("evaluation_mode"),
            "dataset_sha256": provenance_payload.get("dataset_sha256"),
            "epsilon": (provenance_payload.get("attack") or {}).get("epsilon"),
            "pgd_steps": (provenance_payload.get("attack") or {}).get("pgd_steps"),
            "num_samples": snap_meta.get("num_samples"),
        },
        limitations=[
            "Baseline provenance verifies snapshot & checkpoint SHA-256 identity on the configured benchmark fixture.",
        ],
        source_ref=source_ref,
        generated_at=str(provenance_payload.get("created_at") or snap_meta.get("timestamp") or utc_now_iso()),
    )


def bind_regression_gate_result(
    model: ModelRecord,
    gate_result: Any,
    candidate_snapshot: Any,
    *,
    source_ref: Optional[str] = None,
) -> SecurityEvidenceRecord:
    """Bind an in-memory RegressionGateResult + candidate EvaluationSnapshot."""
    meta = getattr(candidate_snapshot, "metadata", None)
    extra = getattr(meta, "extra", {}) if meta else {}
    ev_sha = str(extra.get("checkpoint_sha256") or "").strip().lower()
    verdict_val = getattr(getattr(gate_result, "verdict", None), "value", str(getattr(gate_result, "verdict", "FAIL")))

    if not ev_sha:
        status = CheckStatus.FAIL.value
        summary = "Candidate snapshot has no checkpoint_sha256 in metadata.extra; cannot bind securely."
    elif ev_sha != model.sha256.lower():
        status = CheckStatus.FAIL.value
        summary = f"Regression snapshot SHA-256 mismatch ({ev_sha[:12]} vs {model.sha256[:12]})."
    else:
        status = verdict_val if verdict_val in ("PASS", "WARN", "FAIL") else CheckStatus.FAIL.value
        summary = str(getattr(gate_result, "summary", f"Regression gate verdict: {status}"))

    metrics = dict(getattr(candidate_snapshot, "metrics", {}) or {})
    fgsm_m = extra.get("fgsm_metrics", {})
    pgd_m = extra.get("pgd_metrics", {})
    if isinstance(fgsm_m, dict) and fgsm_m.get("retention") is not None:
        metrics["fgsm_retention"] = fgsm_m.get("retention")
    if isinstance(pgd_m, dict) and pgd_m.get("retention") is not None:
        metrics["pgd_retention"] = pgd_m.get("retention")

    atlas = []
    if extra.get("perturbation_is_adversarial"):
        for key in ("fgsm_tag_suppression", "pgd_tag_suppression", "evasion_goal", "checkpoint_provenance", "model_integrity"):
            entry = _atlas_entry_from_key(key, status="PASS" if status != "FAIL" else "FAIL")
            if entry:
                atlas.append(entry)
    else:
        for key in ("checkpoint_provenance", "model_integrity"):
            entry = _atlas_entry_from_key(key, status="PASS" if status != "FAIL" else "FAIL")
            if entry:
                atlas.append(entry)

    return SecurityEvidenceRecord(
        evidence_id=f"ev-reg-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=ev_sha or model.sha256,
        source_module="regression_gate",
        status=status,
        summary=summary,
        metrics=metrics,
        atlas_mappings=atlas,
        evaluation_config={
            "dataset_name": getattr(meta, "dataset_name", None),
            "epsilon": getattr(meta, "epsilon", None),
            "pgd_steps": getattr(meta, "pgd_steps", None),
            "num_samples": getattr(meta, "num_samples", None),
            "perturbation_method": extra.get("perturbation_method"),
            "perturbation_is_adversarial": extra.get("perturbation_is_adversarial"),
        },
        limitations=list(getattr(gate_result, "limitations", []) or []),
        source_ref=source_ref,
        generated_at=str(getattr(meta, "timestamp", None) or utc_now_iso()),
    )


def bind_red_team_run_evidence(
    model: ModelRecord,
    run_payload: Mapping[str, Any],
    *,
    checkpoint_sha256_override: Optional[str] = None,
    source_ref: Optional[str] = None,
) -> SecurityEvidenceRecord:
    """Bind an Adaptive Red-Team Orchestrator mission run JSON to a registered model."""
    assessment = dict(run_payload.get("final_assessment") or {})
    meta = dict(run_payload.get("model_metadata") or {})
    preflight = dict(run_payload.get("preflight_result") or {})
    preflight_meta = dict(
        ((preflight.get("checks") or {}).get("model_provenance") or {}).get("metadata") or {}
    )
    anomalies = list(run_payload.get("anomalies_detected") or [])
    ev_sha = str(
        checkpoint_sha256_override
        or run_payload.get("checkpoint_sha256")
        or meta.get("checkpoint_sha256")
        or preflight_meta.get("checkpoint_sha256")
        or ""
    ).strip().lower()

    overall_status = str(assessment.get("overall_status") or "INCONCLUSIVE").upper()
    exec_integrity = run_payload.get("execution_integrity_passed")
    if exec_integrity is None:
        exec_integrity = bool(
            preflight.get("passed", True)
            and not anomalies
            and overall_status != "INTEGRITY_FAILED"
        )

    if overall_status == "INTEGRITY_FAILED" or not exec_integrity:
        status = CheckStatus.FAIL.value
        summary = str(
            assessment.get("overall_summary")
            or "Red-team execution integrity check failed or anomalies were recorded."
        )
    elif not ev_sha:
        status = "INCONCLUSIVE"
        summary = "Red-team run lacks checkpoint_sha256 provenance; cannot bind to checkpoint hash."
    elif ev_sha != model.sha256.lower():
        status = CheckStatus.FAIL.value
        summary = f"Red-team run SHA-256 ({ev_sha[:12]}) does not match model SHA-256 ({model.sha256[:12]})."
    elif overall_status == "SECURE_UNDER_SCOPE":
        status = CheckStatus.PASS.value
        summary = str(assessment.get("overall_summary") or "Red-team mission completed: SECURE_UNDER_SCOPE.")
    elif overall_status == "MODERATE_VULNERABILITY":
        status = CheckStatus.WARN.value
        summary = str(assessment.get("overall_summary") or "Red-team mission observed moderate vulnerability.")
    elif overall_status == "CRITICAL_VULNERABILITY":
        status = CheckStatus.FAIL.value
        summary = str(assessment.get("overall_summary") or f"Red-team mission reported {overall_status}.")
    else:
        status = "INCONCLUSIVE"
        summary = str(assessment.get("overall_summary") or f"Red-team mission status: {overall_status}.")

    tested_attacks = [str(a).upper() for a in assessment.get("tested_attacks", []) or []]
    atlas_status = "PASS" if status == "PASS" else ("WARN" if status == "WARN" else ("FAIL" if status == "FAIL" else "NOT_RUN"))
    atlas = []
    if "FGSM" in tested_attacks:
        entry = _atlas_entry_from_key("fgsm_tag_suppression", status=atlas_status)
        if entry:
            atlas.append(entry)
    if "PGD" in tested_attacks:
        entry = _atlas_entry_from_key("pgd_tag_suppression", status=atlas_status)
        if entry:
            atlas.append(entry)
    if tested_attacks:
        entry = _atlas_entry_from_key("evasion_goal", status=atlas_status)
        if entry:
            atlas.append(entry)

    ram_mode = bool(run_payload.get("ram_mode", False))
    legacy_schema = ram_mode and "worst_tag_preservation_rate" not in assessment
    worst_pres = assessment.get("worst_tag_preservation_rate", assessment.get("worst_adversarial_accuracy"))
    max_loss = assessment.get("max_tag_loss_rate", assessment.get("max_attack_success_rate"))

    return SecurityEvidenceRecord(
        evidence_id=f"ev-redteam-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=ev_sha,
        source_module="red_team_orchestrator",
        status=status,
        summary=summary,
        metrics={
            "run_id": run_payload.get("run_id"),
            "overall_status": overall_status,
            "execution_integrity_passed": bool(exec_integrity),
            "worst_tag_preservation_rate": worst_pres,
            "max_tag_loss_rate": max_loss,
            "tested_attacks": tested_attacks,
            "budget_consumed": assessment.get("budget_consumed"),
        },
        atlas_mappings=atlas,
        evaluation_config={
            "ram_mode": ram_mode,
            "legacy_schema": legacy_schema,
            "epsilon": (run_payload.get("config") or {}).get("epsilon"),
            "pgd_steps": (run_payload.get("config") or {}).get("pgd_steps"),
        },
        limitations=list(assessment.get("scientific_limitations") or assessment.get("limitations") or ["Red-team mission covers only tested attacks and sample image(s)."]),
        source_ref=source_ref,
        generated_at=str(assessment.get("timestamp") or run_payload.get("timestamp") or utc_now_iso()),
    )


def bind_gradient_masking_evidence(
    model: ModelRecord,
    report: Mapping[str, Any],
    *,
    checkpoint_sha256_override: Optional[str] = None,
    source_ref: Optional[str] = None,
) -> SecurityEvidenceRecord:
    """Bind a Gradient Masking Diagnostic report to a registered model."""
    raw_status = str(report.get("status") or "INCONCLUSIVE").upper()
    ev_sha = str(checkpoint_sha256_override or report.get("checkpoint_sha256") or model.sha256).strip().lower()

    if ev_sha != model.sha256.lower():
        status = CheckStatus.FAIL.value
        summary = "Gradient masking report SHA-256 does not match registered model."
    elif raw_status == "NO_STRONG_SIGNAL":
        status = CheckStatus.PASS.value
        summary = str(report.get("summary") or "No strong gradient masking signal detected.")
    elif raw_status == "WARNING":
        status = CheckStatus.WARN.value
        summary = str(report.get("summary") or "Potential gradient masking signals detected.")
    elif raw_status == "NOT_RUN":
        status = CheckStatus.NOT_RUN.value
        summary = str(report.get("summary") or "Gradient masking diagnostic was not run.")
    else:
        status = "INCONCLUSIVE"
        summary = str(report.get("summary") or f"Gradient masking status: {raw_status}.")

    return SecurityEvidenceRecord(
        evidence_id=f"ev-gm-{uuid.uuid4().hex[:10]}",
        model_id=model.model_id,
        model_version=model.version,
        checkpoint_sha256=ev_sha,
        source_module="gradient_masking",
        status=status,
        summary=summary,
        metrics={
            "raw_status": raw_status,
            "warning_reasons": list(report.get("warning_reasons", [])),
        },
        atlas_mappings=[item for item in (_atlas_entry_from_key("model_integrity", status=status),) if item],
        evaluation_config=dict(report.get("config", {})),
        limitations=list(report.get("limitations", []) or ["Gradient masking diagnostics are heuristic, not proof."]),
        source_ref=source_ref,
        generated_at=str(report.get("generated_at") or utc_now_iso()),
    )


def load_json_file(path: str | Path) -> Dict[str, Any]:
    """Read a JSON object file safely."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}.")
    return data
