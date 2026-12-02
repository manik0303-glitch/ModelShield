"""Integration tests for unified Adaptive Red-Team Orchestrator + Blue Team Security Passport."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from blue_team.demo import _create_isolated_safe_checkpoint
from blue_team.enforcement import reset_cached_gateway
from blue_team.gateway import AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionPolicy, SecurityEvidenceRecord
from blue_team.store import BlueTeamStore
from evaluation.atlas_mapping import ATLAS_REGISTRY
from orchestrator.engine import RedTeamOrchestrator


def _make_ci_pass_ev(model_id: str, version: str, sha256: str) -> SecurityEvidenceRecord:
    atlas = [
        {
            "test_key": m.test_key,
            "technique_id": m.technique_id,
            "technique_name": m.technique_name,
            "parent_id": m.parent_id,
            "role": m.role,
            "status": "PASS",
            "evidence": {"checkpoint_sha256": sha256},
            "limitations": m.limitations,
        }
        for m in (
            ATLAS_REGISTRY["checkpoint_provenance"],
            ATLAS_REGISTRY["model_integrity"],
            ATLAS_REGISTRY["fgsm_tag_suppression"],
            ATLAS_REGISTRY["pgd_tag_suppression"],
        )
    ]
    return SecurityEvidenceRecord(
        evidence_id=f"ev-ci-{sha256[:8]}",
        model_id=model_id,
        model_version=version,
        checkpoint_sha256=sha256,
        source_module="ci_gate",
        status="PASS",
        summary="CI Gate PASS",
        metrics={"semantic_consistency": 82.0, "fgsm_retention": 90.0},
        atlas_mappings=atlas,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )


def _sample_ram_run_payload(
    *,
    run_id: str,
    sha256: str | None,
    overall_status: str = "SECURE_UNDER_SCOPE",
    max_tag_loss_rate: float = 10.0,
    worst_tag_preservation_rate: float = 90.0,
    preflight_passed: bool = True,
    anomalies: list | None = None,
    timestamp: str | None = None,
) -> dict:
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    return {
        "run_id": run_id,
        "model_name": "RAM++ Swin-L",
        "dataset_name": "Investigation: demo.png",
        "ram_mode": True,
        "checkpoint_sha256": sha256,
        "model_metadata": {
            "architecture": "RAM++ Swin-L",
            "checkpoint": "ram_plus_swin_large_14m.pth",
            "checkpoint_sha256": sha256,
        },
        "execution_integrity_passed": preflight_passed and not anomalies and overall_status != "INTEGRITY_FAILED",
        "config": {
            "epsilon": 8 / 255,
            "pgd_steps": 10,
            "pgd_alpha": 2 / 255,
            "quantization_levels": 16,
            "max_budget": 5,
        },
        "completed_actions": ["RUN_PREFLIGHT", "RUN_BASELINE", "RUN_FGSM"],
        "preflight_result": {"passed": preflight_passed, "checks": {}, "errors": []},
        "decisions": [
            {
                "step_number": 1,
                "action": "RUN_FGSM",
                "reason": "Tested FGSM tag retention.",
                "supporting_evidence": {},
                "expected_information": "FGSM delta",
                "budget_cost": 1,
                "remaining_budget": 4,
                "timestamp": ts,
            }
        ],
        "step_history": [],
        "final_assessment": {
            "run_id": run_id,
            "model_name": "RAM++ Swin-L",
            "overall_status": overall_status,
            "overall_summary": f"Assessment {overall_status}",
            "worst_tag_preservation_rate": worst_tag_preservation_rate,
            "max_tag_loss_rate": max_tag_loss_rate,
            "tested_attacks": ["FGSM", "PGD"] if preflight_passed else [],
            "tested_defenses": [],
            "key_findings": ["Measured RAM++ tag preservation."],
            "trust_warnings": [],
            "untested_vectors": ["AutoAttack"],
            "scientific_limitations": ["Single-image audit."],
            "recommendations": [],
            "budget_allocated": 5,
            "budget_consumed": 3,
            "execution_duration_seconds": 1.2,
            "timestamp": ts,
        },
        "anomalies_detected": anomalies or [],
        "sample_inspection": {"baseline_tags": ["dog", "grass"]},
        "detailed_samples": [],
        "class_metrics": {
            "dog": {"clean_score_percent": 92.0, "clean_active": True, "fgsm_score_percent": 85.0, "fgsm_active": True},
        },
        "flip_matrix": {},
        "discoveries": [],
    }


class TestUnifiedOrchestratorIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="ms_unified_orch_"))
        self.store = BlueTeamStore(store_dir=self.tmp_dir / "store")
        self.gateway = AdmissionGateway(store=self.store, secret_key="unified-test-secret")
        self.art_dir = self.tmp_dir / "artifacts"
        self.art_dir.mkdir(parents=True, exist_ok=True)
        reset_cached_gateway()

    def tearDown(self) -> None:
        reset_cached_gateway()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_red_team_evidence_binding_accuracy_and_policy_enforcement(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "ram_rt.pth", seed=17)
        rec = self.gateway.register_model(
            model_id="ram-rt-v1",
            name="RAM++ Swin-L",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "verified-release"},
        )
        self.gateway.bind_evidence(_make_ci_pass_ev(rec.model_id, rec.version, rec.sha256))

        # Enable policy requiring Red-Team Orchestrator evidence
        strict_rt_policy = AdmissionPolicy(
            policy_id="require-rt-policy",
            require_red_team_evidence=True,
            max_red_team_tag_loss_rate=50.0,
            max_evidence_age_hours=24.0,
        )
        self.store.save_policy(strict_rt_policy, set_active=True)

        # 1. Missing Red-Team evidence must block passport issuance
        with self.assertRaises(PassportLifecycleError):
            self.gateway.issue_passport(rec.model_id, policy_id=strict_rt_policy.policy_id)

        # 2. Integrity-failed Red-Team run must NEVER become PASS even if other metrics look ok
        bad_integrity = _sample_ram_run_payload(
            run_id="rt-bad-int",
            sha256=rec.sha256,
            overall_status="INTEGRITY_FAILED",
            preflight_passed=False,
            anomalies=["Preflight failed"],
        )
        ev_bad = self.gateway.bind_red_team_run(rec.model_id, bad_integrity)
        self.assertEqual(ev_bad.status, "FAIL")
        self.assertFalse(self.gateway.evaluate_policy(rec.model_id, policy_id=strict_rt_policy.policy_id).eligible_for_passport)

        # 3. Missing-SHA256 historical run must be INCONCLUSIVE and never satisfy required policy
        no_hash = _sample_ram_run_payload(run_id="rt-no-hash", sha256=None, overall_status="SECURE_UNDER_SCOPE")
        ev_nohash = self.gateway.bind_red_team_run(rec.model_id, no_hash)
        self.assertEqual(ev_nohash.status, "INCONCLUSIVE")
        self.assertEqual(ev_nohash.checkpoint_sha256, "")

        # 4. Stale valid run must NOT pass
        stale_ts = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
        stale_run = _sample_ram_run_payload(run_id="rt-stale", sha256=rec.sha256, timestamp=stale_ts)
        self.gateway.bind_red_team_run(rec.model_id, stale_run)
        self.assertFalse(self.gateway.evaluate_policy(rec.model_id, policy_id=strict_rt_policy.policy_id).eligible_for_passport)

        # 5. Hash-mismatched run must be FAIL
        wrong_hash = _sample_ram_run_payload(run_id="rt-wrong-hash", sha256="f" * 64)
        ev_wrong = self.gateway.bind_red_team_run(rec.model_id, wrong_hash)
        self.assertEqual(ev_wrong.status, "FAIL")

        # 6. Fresh, valid, matching-SHA256 Red-Team run passes and enables passport issuance
        good_run = _sample_ram_run_payload(
            run_id="rt-valid",
            sha256=rec.sha256,
            overall_status="SECURE_UNDER_SCOPE",
            max_tag_loss_rate=12.5,
            worst_tag_preservation_rate=87.5,
        )
        ev_good = self.gateway.bind_red_team_run(rec.model_id, good_run)
        self.assertEqual(ev_good.status, "PASS")
        passport = self.gateway.issue_passport(rec.model_id, policy_id=strict_rt_policy.policy_id)
        self.assertTrue(self.gateway.authorize_inference(model_id=rec.model_id).allowed)
        self.assertIsNotNone(passport.passport_id)

    def test_orchestrator_persists_checkpoint_sha256_when_model_metadata_has_checkpoint(self) -> None:
        import torch

        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "orch_ckpt.pth", seed=21)
        dummy_model = torch.nn.Linear(4, 2)
        dummy_model.model_metadata = {"architecture": "RAM++ Swin-L", "checkpoint": str(ckpt)}

        orch = RedTeamOrchestrator(
            model=dummy_model,
            device=torch.device("cpu"),
            images=torch.zeros(1, 3, 4, 4),
            labels=torch.tensor([0]),
            config={"attacks": {"fgsm": {"epsilon": 0.03}}},
            max_budget=2,
            results_dir=str(self.tmp_dir / "runs"),
            ram_mode=False,
        )
        meta = orch._resolve_model_provenance()
        self.assertIn("checkpoint_sha256", meta)
        self.assertEqual(len(meta["checkpoint_sha256"]), 64)

    def test_unified_app_navigation_renders_orchestrator_and_replay_audit(self) -> None:
        from streamlit.testing.v1 import AppTest

        repo_root = Path(__file__).resolve().parents[1]
        self.assertFalse((repo_root / "red_team_app.py").exists(), "red_team_app.py should be retired")

        app_path = repo_root / "app.py"
        old_env = os.environ.get("MODELSHIELD_BLUE_TEAM_DIR")
        os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = str(self.tmp_dir / "store")
        reset_cached_gateway()
        try:
            app = AppTest.from_file(str(app_path)).run(timeout=60)
            self.assertFalse(app.exception)
            red_workspaces = app.sidebar.radio[0].options
            self.assertIn("Adaptive Red-Team Orchestrator", red_workspaces)
            self.assertNotIn("Security Passport & Gateway", red_workspaces)

            app.sidebar.radio[0].set_value("Adaptive Red-Team Orchestrator").run(timeout=60)
            self.assertFalse(app.exception)

            app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=60)
            self.assertFalse(app.exception)
            blue_workspaces = app.sidebar.radio[0].options
            self.assertIn("Security Passport & Gateway", blue_workspaces)
            self.assertNotIn("Adaptive Red-Team Orchestrator", blue_workspaces)
            app.sidebar.button_group(key="ms_team_mode").set_value("Red Team").run(timeout=60)
            app.sidebar.radio[0].set_value("Adaptive Red-Team Orchestrator").run(timeout=60)
            self.assertFalse(app.exception)

            # Switch to Replay Audit with a mocked/persisted RAM++ run and Batch Analytics cleanly
            from unittest.mock import patch

            sample_run = _sample_ram_run_payload(run_id="ms-run-replay-test", sha256="a" * 64)
            with patch("orchestrator.ui.load_persisted_runs", return_value=[sample_run]):
                app.radio(key="ms_mission_mode").set_value("📜 Replay Audit").run(timeout=60)
                self.assertFalse(app.exception)
            app.radio(key="ms_mission_mode").set_value("📊 Batch Analytics").run(timeout=60)
            self.assertFalse(app.exception)
        finally:
            if old_env is None:
                os.environ.pop("MODELSHIELD_BLUE_TEAM_DIR", None)
            else:
                os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = old_env
            reset_cached_gateway()


if __name__ == "__main__":
    unittest.main()
