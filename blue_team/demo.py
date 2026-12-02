"""Isolated Industrial Demonstration scenarios and real RAM++ registration helper."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from blue_team.evidence_binder import load_json_file
from blue_team.gateway import AdmissionDeniedError, AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionPolicy, SecurityEvidenceRecord, utc_now_iso
from blue_team.store import BlueTeamStore
from config import get_ram_plus_paths
from evaluation.atlas_mapping import ATLAS_REGISTRY

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _create_isolated_safe_checkpoint(path: Path, *, seed: int = 7) -> Path:
    """Create a small, harmless weights-only PyTorch tensor state_dict for isolated testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    state_dict = {
        "visual_encoder.patch_embed.weight": torch.randn(4, 3, 2, 2, generator=gen),
        "tag_head.weight": torch.randn(8, 4, generator=gen),
        "tag_head.bias": torch.zeros(8),
    }
    torch.save(state_dict, str(path))
    return path


def _test_inference_fn(model_record, image) -> Dict[str, Any]:
    """Deterministic lightweight inference handler for isolated test artifacts."""
    return {
        "tags": ["verified-artifact", "isolated-demo", "rampp-contract"],
        "model_id": model_record.model_id,
        "checkpoint_sha256": model_record.sha256,
        "input_preview": str(type(image).__name__),
    }


def _make_demo_pass_evidence(model_id: str, model_version: str, sha256: str, status: str = "PASS") -> SecurityEvidenceRecord:
    """Create bound gate evidence matching an isolated test artifact's exact SHA-256."""
    atlas = []
    for key in ("checkpoint_provenance", "model_integrity", "fgsm_tag_suppression", "pgd_tag_suppression", "evasion_goal"):
        m = ATLAS_REGISTRY[key]
        atlas.append(
            {
                "test_key": m.test_key,
                "technique_id": m.technique_id,
                "technique_name": m.technique_name,
                "parent_id": m.parent_id,
                "role": m.role,
                "status": "PASS" if status == "PASS" else "FAIL",
                "evidence": {"checkpoint_sha256": sha256},
                "limitations": m.limitations,
            }
        )
    return SecurityEvidenceRecord(
        evidence_id=f"ev-demo-{status.lower()}-{sha256[:8]}",
        model_id=model_id,
        model_version=model_version,
        checkpoint_sha256=sha256,
        source_module="ci_gate",
        status=status,
        summary=(
            "Isolated demonstration CI gate PASSED all thresholds."
            if status == "PASS"
            else "Isolated demonstration CI gate FAILED regression threshold (PGD retention drop > max)."
        ),
        metrics={
            "semantic_consistency": 78.5 if status == "PASS" else 12.0,
            "fgsm_retention": 86.0 if status == "PASS" else 24.0,
            "pgd_retention": 78.5 if status == "PASS" else 12.0,
            "mean_jaccard_similarity": 78.5 if status == "PASS" else 12.0,
        },
        atlas_mappings=atlas,
        evaluation_config={"isolated_demo": True, "epsilon": 4 / 255, "pgd_steps": 10},
        limitations=["Isolated test-artifact evidence for Blue Team admission demonstration."],
        generated_at=utc_now_iso(),
    )


def register_workspace_rampp_baseline(
    gateway: AdmissionGateway,
    *,
    actor: str = "blue_team_operator",
) -> Dict[str, Any]:
    """
    Register the configured local RAM++ Swin-L checkpoint (read-only!) and bind
    genuine baseline/CI evidence when SHA-256 matches, without modifying the checkpoint.
    """
    paths = get_ram_plus_paths()
    ckpt = paths["checkpoint_path"]
    if not ckpt.is_file():
        return {"available": False, "reason": f"RAM++ checkpoint not found at {ckpt}."}

    existing = gateway.store.find_models_by_checkpoint_path(ckpt)
    if existing:
        model = existing[0]
    else:
        model = gateway.register_model(
            model_id="rampp-swin-l-14m-v1",
            name="RAM++ Swin-L (14M)",
            version="1.0.0",
            architecture="ram_plus_swin_large",
            checkpoint_path=ckpt,
            provenance={
                "source": "HuggingFace: xinyu1205/recognize-anything-plus-model",
                "upstream_commit": "7cb804a8609e9f4b1a50b7f31436d2df40bb9481",
                "read_only_binding": True,
            },
            config={"image_size": 384, "tag_threshold": 0.68, "num_tags": 4585},
            actor=actor,
        )

    bound_sources: List[str] = []
    snap_path = PROJECT_ROOT / "ci" / "baselines" / "rampp_baseline_snapshot.json"
    prov_path = PROJECT_ROOT / "ci" / "baselines" / "rampp_baseline_provenance.json"
    if snap_path.is_file() and prov_path.is_file():
        prov = load_json_file(prov_path)
        if str(prov.get("checkpoint_sha256", "")).lower() == model.sha256.lower():
            gateway.bind_baseline_provenance_files(model.model_id, snap_path, prov_path, actor=actor)
            bound_sources.append("ci/baselines/rampp_baseline_provenance.json")

    ci_ev_path = PROJECT_ROOT / "ci_out" / "rampp_gate_evidence.json"
    if ci_ev_path.is_file():
        gateway.bind_ci_gate_file(model.model_id, ci_ev_path, actor=actor)
        bound_sources.append("ci_out/rampp_gate_evidence.json")

    evaluation = gateway.evaluate_policy(model.model_id, verify_disk_integrity=False)
    return {
        "available": True,
        "model": model.to_dict(),
        "bound_sources": bound_sources,
        "evaluation": evaluation.to_dict(),
    }


def run_industrial_demonstration(
    *,
    demo_root: Optional[str | Path] = None,
    store_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute all 5 required Blue Team industrial demonstration scenarios using isolated
    test artifacts (never touching or modifying the real RAM++ checkpoint).
    """
    base_dir = Path(demo_root or (PROJECT_ROOT / "results" / "blue_team" / "demo_artifacts")).resolve()
    if base_dir.exists():
        shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    demo_store_dir = Path(store_dir or (PROJECT_ROOT / "results" / "blue_team" / "demo_store")).resolve()
    if demo_store_dir.exists():
        shutil.rmtree(demo_store_dir, ignore_errors=True)

    store = BlueTeamStore(store_dir=demo_store_dir)
    policy = AdmissionPolicy(
        policy_id="demo-zero-trust",
        name="Industrial Demo Zero-Trust Policy",
        min_fgsm_tag_retention=50.0,
        min_pgd_semantic_consistency=20.0,
        require_atlas_coverage=True,
        auto_quarantine_on_tamper=True,
    )
    store.save_policy(policy, set_active=True)
    gateway = AdmissionGateway(store=store)

    scenarios: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Scenario 1: Trusted model with valid evidence -> APPROVED & inference ADMITTED
    # ------------------------------------------------------------------
    trusted_ckpt = _create_isolated_safe_checkpoint(base_dir / "trusted_rampp_test.pth", seed=101)
    trusted_backup = base_dir / "trusted_rampp_test.pth.clean_backup"
    shutil.copy2(trusted_ckpt, trusted_backup)

    m1 = gateway.register_model(
        model_id="demo-trusted-rampp-v1",
        name="RAM++ Swin-L (Isolated Verified Artifact)",
        version="1.0.0",
        checkpoint_path=trusted_ckpt,
        provenance={"source": "ModelShield-Verified-Registry", "build": "ci-demo-001"},
        config={"image_size": 384, "num_tags": 4585},
        actor="ci_pipeline",
        is_demo_artifact=True,
    )
    gateway.bind_evidence(_make_demo_pass_evidence(m1.model_id, m1.version, m1.sha256, status="PASS"))
    passport1 = gateway.issue_passport(m1.model_id, policy_id=policy.policy_id, actor="security_officer")
    inf1 = gateway.run_protected_inference(
        model_id=m1.model_id,
        image="demo_image.png",
        actor="demo_client",
        target_environment="research_sandbox",
        inference_fn=_test_inference_fn,
    )
    scenarios.append(
        {
            "id": "scenario_1_trusted_admit",
            "title": "1. Trusted Model Approved & Inference Permitted",
            "passed": inf1["admission"]["allowed"] is True and inf1["passport_id"] == passport1.passport_id,
            "verdict": inf1["admission"]["verdict"],
            "passport_id": passport1.passport_id,
            "detail": inf1["admission"]["reason"],
            "output": inf1["output"],
        }
    )

    # ------------------------------------------------------------------
    # Scenario 2: Harmless test artifact with integrity mismatch -> REJECTED before load & QUARANTINED
    # ------------------------------------------------------------------
    # Append harmless trailing bytes to simulate unauthorized modification without touching real RAM++
    with trusted_ckpt.open("ab") as fh:
        fh.write(b"\x00TAMPER_BYTE_TEST")

    load_called = False

    def _should_not_run(rec, img):
        nonlocal load_called
        load_called = True
        return _test_inference_fn(rec, img)

    s2_verdict = None
    s2_reason = ""
    try:
        gateway.run_protected_inference(
            model_id=m1.model_id,
            image="demo_image.png",
            actor="demo_client",
            target_environment="research_sandbox",
            inference_fn=_should_not_run,
        )
    except AdmissionDeniedError as exc:
        s2_verdict = exc.decision.verdict
        s2_reason = exc.decision.reason

    m1_after_tamper = store.get_model(m1.model_id)
    scenarios.append(
        {
            "id": "scenario_2_integrity_mismatch",
            "title": "2. Integrity Mismatch Rejected Before Loading & Quarantined",
            "passed": (
                not load_called
                and s2_verdict == "QUARANTINE"
                and m1_after_tamper is not None
                and m1_after_tamper.status == "QUARANTINED"
            ),
            "verdict": s2_verdict or "ERROR",
            "model_status": m1_after_tamper.status if m1_after_tamper else "UNKNOWN",
            "model_loaded": load_called,
            "detail": s2_reason,
        }
    )

    # ------------------------------------------------------------------
    # Scenario 3: Missing or failed security evidence -> Prevented from deployment
    # ------------------------------------------------------------------
    unverified_ckpt = _create_isolated_safe_checkpoint(base_dir / "missing_evidence_rampp.pth", seed=202)
    m3_missing = gateway.register_model(
        model_id="demo-missing-evidence-v1",
        name="RAM++ Candidate (No Evidence)",
        version="1.1.0-rc1",
        checkpoint_path=unverified_ckpt,
        provenance={"source": "untested-dev-branch"},
        actor="developer",
        is_demo_artifact=True,
    )
    missing_blocked = False
    missing_err = ""
    try:
        gateway.issue_passport(m3_missing.model_id, policy_id=policy.policy_id, actor="security_officer")
    except PassportLifecycleError as exc:
        missing_blocked = True
        missing_err = str(exc)

    failed_ckpt = _create_isolated_safe_checkpoint(base_dir / "failed_evidence_rampp.pth", seed=303)
    m3_failed = gateway.register_model(
        model_id="demo-failed-evidence-v1",
        name="RAM++ Candidate (Failed Gate)",
        version="1.2.0-rc1",
        checkpoint_path=failed_ckpt,
        provenance={"source": "ci-failed-branch"},
        actor="developer",
        is_demo_artifact=True,
    )
    gateway.bind_evidence(_make_demo_pass_evidence(m3_failed.model_id, m3_failed.version, m3_failed.sha256, status="FAIL"))
    failed_blocked = False
    failed_err = ""
    try:
        gateway.issue_passport(m3_failed.model_id, policy_id=policy.policy_id, actor="security_officer")
    except PassportLifecycleError as exc:
        failed_blocked = True
        failed_err = str(exc)

    d3 = gateway.authorize_inference(model_id=m3_failed.model_id, operation="deploy", actor="demo_deployer")
    scenarios.append(
        {
            "id": "scenario_3_missing_or_failed_evidence",
            "title": "3. Missing or Failed Security Evidence Blocked",
            "passed": missing_blocked and failed_blocked and not d3.allowed,
            "verdict": d3.verdict,
            "detail": f"Missing-evidence blocked ({missing_err}); Failed-evidence blocked ({failed_err})",
        }
    )

    # ------------------------------------------------------------------
    # Scenario 4: Revoked passport -> Subsequent protected inference denied
    # ------------------------------------------------------------------
    revocable_ckpt = _create_isolated_safe_checkpoint(base_dir / "revocable_rampp.pth", seed=404)
    m4 = gateway.register_model(
        model_id="demo-revocable-rampp-v1",
        name="RAM++ Production Candidate",
        version="2.0.0",
        checkpoint_path=revocable_ckpt,
        provenance={"source": "ModelShield-Release-Pipeline"},
        actor="release_bot",
        is_demo_artifact=True,
    )
    gateway.bind_evidence(_make_demo_pass_evidence(m4.model_id, m4.version, m4.sha256, status="PASS"))
    p4 = gateway.issue_passport(m4.model_id, policy_id=policy.policy_id, actor="security_officer")
    gateway.revoke_passport(p4.passport_id, reason="CVE-2026-DEMO supply chain advisory revocation", actor="soc_lead")

    s4_denied = False
    s4_verdict = None
    s4_reason = ""
    try:
        gateway.run_protected_inference(
            model_id=m4.model_id,
            image="demo_image.png",
            actor="demo_client",
            target_environment="research_sandbox",
            inference_fn=_test_inference_fn,
        )
    except AdmissionDeniedError as exc:
        s4_denied = True
        s4_verdict = exc.decision.verdict
        s4_reason = exc.decision.reason

    scenarios.append(
        {
            "id": "scenario_4_revoked_passport",
            "title": "4. Revoked Passport Denies Subsequent Inference",
            "passed": s4_denied and s4_verdict == "DENY",
            "verdict": s4_verdict or "ERROR",
            "passport_id": p4.passport_id,
            "detail": s4_reason,
        }
    )

    # ------------------------------------------------------------------
    # Scenario 5: Authorized review & reverification -> Restores eligible model to service
    # ------------------------------------------------------------------
    shutil.copy2(trusted_backup, trusted_ckpt)  # Restore clean untampered artifact
    restored_model, rest_eval, rest_passport = gateway.review_and_reverify_model(
        m1.model_id,
        reviewer="lead_blue_team_reviewer",
        review_notes="Confirmed tampered file replaced with verified artifact; SHA-256 & gate evidence reverified.",
        issue_new_passport=True,
        policy_id=policy.policy_id,
    )
    inf5 = gateway.run_protected_inference(
        model_id=m1.model_id,
        image="demo_image.png",
        actor="demo_client",
        target_environment="research_sandbox",
        inference_fn=_test_inference_fn,
    )
    scenarios.append(
        {
            "id": "scenario_5_authorized_recovery",
            "title": "5. Authorized Review & Reverification Restores Service",
            "passed": (
                restored_model.status == "APPROVED"
                and rest_eval.eligible_for_passport
                and rest_passport is not None
                and inf5["admission"]["allowed"] is True
            ),
            "verdict": inf5["admission"]["verdict"],
            "new_passport_id": rest_passport.passport_id if rest_passport else None,
            "detail": inf5["admission"]["reason"],
        }
    )

    return {
        "all_passed": all(s["passed"] for s in scenarios),
        "scenarios": scenarios,
        "store_dir": str(demo_store_dir),
        "events_count": len(store.list_events()),
    }
