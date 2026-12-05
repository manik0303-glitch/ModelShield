"""Comprehensive tests for ModelShield Blue Team Security Passport & Admission Gateway."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import torch

from blue_team.artifact_safety import compute_file_sha256, inspect_checkpoint_safety
from blue_team.auth import AuthorizationError, Role
from blue_team.challenge import MISSIONS, SecurityClearanceChallenge
from blue_team.ci_admission_gate import main as ci_gate_main
from blue_team.ci_admission_gate import run_headless_admission_gate
from blue_team.demo import _create_isolated_safe_checkpoint, run_industrial_demonstration
from blue_team.enforcement import enforce_checkpoint_admission, reset_cached_gateway
from blue_team.gateway import AdmissionDeniedError, AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionPolicy, SecurityEvidenceRecord
from blue_team.store import BlueTeamStore
from evaluation.atlas_mapping import ATLAS_REGISTRY
from model.ram_loader import load_ram_candidate_model


class _MaliciousPayloadMarker:
    """Used strictly to emit a static pickle GLOBAL opcode without executing anything."""

    def __reduce__(self):
        return (os.system, ("echo SHOULD_NEVER_EXECUTE",))


def _make_evidence(
    model_id: str,
    version: str,
    sha256: str,
    *,
    source_module: str = "ci_gate",
    status: str = "PASS",
    generated_at: str | None = None,
    with_atlas: bool = True,
    metrics: dict | None = None,
) -> SecurityEvidenceRecord:
    atlas = []
    if with_atlas:
        for key in ("checkpoint_provenance", "model_integrity", "fgsm_tag_suppression", "pgd_tag_suppression"):
            m = ATLAS_REGISTRY[key]
            atlas.append(
                {
                    "test_key": m.test_key,
                    "technique_id": m.technique_id,
                    "technique_name": m.technique_name,
                    "parent_id": m.parent_id,
                    "role": m.role,
                    "status": "PASS" if status in ("PASS", "WARN") else status,
                    "evidence": {"checkpoint_sha256": sha256},
                    "limitations": m.limitations,
                }
            )
    return SecurityEvidenceRecord(
        evidence_id=f"ev-{source_module}-{sha256[:8]}-{status.lower()}",
        model_id=model_id,
        model_version=version,
        checkpoint_sha256=sha256,
        source_module=source_module,
        status=status,
        summary=f"{source_module} status={status}",
        metrics=metrics or {"semantic_consistency": 80.0, "fgsm_retention": 88.0, "pgd_retention": 80.0},
        atlas_mappings=atlas,
        generated_at=generated_at or datetime.now(timezone.utc).isoformat(),
    )


class TestBlueTeamSecurityPassportAndGateway(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="ms_blue_team_test_"))
        self.store_dir = self.tmp_dir / "store"
        self.art_dir = self.tmp_dir / "artifacts"
        self.art_dir.mkdir(parents=True, exist_ok=True)
        self.store = BlueTeamStore(store_dir=self.store_dir)
        self.gateway = AdmissionGateway(store=self.store, secret_key="unit-test-secret")
        reset_cached_gateway()

    def tearDown(self) -> None:
        reset_cached_gateway()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Static Artifact Safety Tests (no untrusted execution)
    # ------------------------------------------------------------------
    def test_static_safety_accepts_safe_state_dict_and_rejects_malicious_pickle(self) -> None:
        safe_ckpt = _create_isolated_safe_checkpoint(self.art_dir / "safe.pth", seed=1)
        safe_report = inspect_checkpoint_safety(safe_ckpt)
        self.assertTrue(safe_report.safe)
        self.assertEqual(safe_report.blocked_globals, [])
        self.assertGreater(safe_report.pickle_ops_scanned, 0)

        # Craft raw pickle with os.system / posix.system opcode
        evil_ckpt = self.art_dir / "evil.pth"
        evil_ckpt.write_bytes(pickle.dumps(_MaliciousPayloadMarker()))
        evil_report = inspect_checkpoint_safety(evil_ckpt)
        self.assertFalse(evil_report.safe)
        self.assertTrue(len(evil_report.blocked_globals) >= 1)

        # Registering malicious checkpoint must auto-quarantine without loading it
        rec = self.gateway.register_model(
            name="EvilModel",
            version="0.1.0",
            checkpoint_path=evil_ckpt,
            provenance={"source": "untrusted-upload"},
        )
        self.assertEqual(rec.status, "QUARANTINED")
        decision = self.gateway.authorize_inference(model_id=rec.model_id)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.verdict, "QUARANTINE")

    def test_static_safety_rejects_empty_and_corrupt_files(self) -> None:
        empty_ckpt = self.art_dir / "empty.pth"
        empty_ckpt.write_bytes(b"")
        self.assertFalse(inspect_checkpoint_safety(empty_ckpt).safe)

        corrupt_ckpt = self.art_dir / "corrupt.pth"
        corrupt_ckpt.write_bytes(b"NOT_A_PYTORCH_CHECKPOINT_BYTES")
        self.assertFalse(inspect_checkpoint_safety(corrupt_ckpt).safe)

    # ------------------------------------------------------------------
    # 2. Evidence Binding & Strict Non-Pass Semantics
    # ------------------------------------------------------------------
    def test_missing_stale_not_run_and_hash_mismatched_evidence_blocked(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "cand.pth", seed=2)
        rec = self.gateway.register_model(
            model_id="cand-v1",
            name="RAM++ Candidate",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "ci-pipeline"},
        )

        # Missing evidence
        with self.assertRaises(PassportLifecycleError):
            self.gateway.issue_passport(rec.model_id)

        # NOT_RUN evidence must NEVER pass
        self.gateway.bind_evidence(
            _make_evidence(rec.model_id, rec.version, rec.sha256, status="NOT_RUN")
        )
        ev_not_run = self.gateway.evaluate_policy(rec.model_id)
        self.assertFalse(ev_not_run.eligible_for_passport)

        # Hash-mismatched evidence must NEVER pass
        self.gateway.bind_evidence(
            _make_evidence(rec.model_id, rec.version, "0" * 64, status="PASS")
        )
        ev_mismatch = self.gateway.evaluate_policy(rec.model_id)
        self.assertFalse(ev_mismatch.eligible_for_passport)

        # Stale evidence (> max_evidence_age_hours) must NEVER pass
        stale_ts = (datetime.now(timezone.utc) - timedelta(hours=500)).isoformat()
        self.gateway.bind_evidence(
            _make_evidence(rec.model_id, rec.version, rec.sha256, status="PASS", generated_at=stale_ts)
        )
        ev_stale = self.gateway.evaluate_policy(rec.model_id)
        self.assertFalse(ev_stale.eligible_for_passport)

        # Gradient masking WARNING rejected when policy demands clean gradients
        self.gateway.bind_evidence(
            _make_evidence(rec.model_id, rec.version, rec.sha256, status="PASS")
        )
        self.gateway.bind_gradient_masking(
            rec.model_id,
            {"status": "WARNING", "summary": "Zero input gradients detected."},
        )
        ev_gm = self.gateway.evaluate_policy(rec.model_id)
        self.assertFalse(ev_gm.eligible_for_passport)

    # ------------------------------------------------------------------
    # 3. Passport Lifecycle, Tamper Detection, Expiry, Renewal & Enforcement
    # ------------------------------------------------------------------
    def test_passport_lifecycle_tamper_expiry_and_enforcement(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "prod.pth", seed=3)
        rec = self.gateway.register_model(
            model_id="prod-v1",
            name="RAM++ Prod",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "verified-release"},
        )
        self.gateway.bind_evidence(_make_evidence(rec.model_id, rec.version, rec.sha256, status="PASS"))
        passport = self.gateway.issue_passport(rec.model_id, ttl_hours=24.0)

        valid, _, _ = self.gateway.verify_passport(passport.passport_id)
        self.assertTrue(valid)

        # Protected inference succeeds when admitted
        out = self.gateway.run_protected_inference(
            model_id=rec.model_id,
            image="sample.png",
            inference_fn=lambda m, img: {"tags": ["ok"], "sha": m.sha256},
        )
        self.assertTrue(out["admission"]["allowed"])
        self.assertEqual(out["output"]["tags"], ["ok"])

        # Tamper with passport expiry in storage -> HMAC digest must catch it
        tampered = self.store.get_passport(passport.passport_id)
        assert tampered is not None
        tampered.expires_at = (datetime.now(timezone.utc) + timedelta(days=3650)).isoformat()
        self.store.save_passport(tampered)
        ok_sig, sig_msg, _ = self.gateway.verify_passport(passport.passport_id)
        self.assertFalse(ok_sig)
        self.assertIn("signature", sig_msg.lower())

        # Restore valid passport and test renewal
        self.store.save_passport(passport)
        renewed = self.gateway.renew_passport(passport.passport_id, ttl_hours=48.0)
        self.assertEqual(renewed.renewal_count, 1)

        # Test expiry blocks inference
        expired_p = self.store.get_passport(passport.passport_id)
        assert expired_p is not None
        expired_p.expires_at = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        expired_p.signature_digest = self.gateway._sign_passport(expired_p)
        self.store.save_passport(expired_p)
        with self.assertRaises(AdmissionDeniedError):
            self.gateway.run_protected_inference(
                model_id=rec.model_id,
                image="sample.png",
                inference_fn=lambda m, img: {"tags": ["should-not-run"]},
            )

    def test_loader_enforcement_blocks_quarantined_candidate_before_torch_load(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "candidate_block.pth", seed=4)
        rec = self.gateway.register_model(
            model_id="block-cand-v1",
            name="RAM++ Candidate",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "staging"},
        )
        self.gateway.quarantine_model(rec.model_id, reason="Suspicious drift", actor="soc")

        with self.assertRaises(AdmissionDeniedError):
            enforce_checkpoint_admission(ckpt, gateway=self.gateway)

        # Verify model.ram_loader.load_ram_candidate_model respects default store enforcement
        old_env = os.environ.get("MODELSHIELD_BLUE_TEAM_DIR")
        os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = str(self.store_dir)
        reset_cached_gateway()
        try:
            with self.assertRaises(AdmissionDeniedError):
                load_ram_candidate_model(ckpt, device="cpu")
        finally:
            if old_env is None:
                os.environ.pop("MODELSHIELD_BLUE_TEAM_DIR", None)
            else:
                os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = old_env
            reset_cached_gateway()

    # ------------------------------------------------------------------
    # 4. Headless CI Admission Gate Exit Codes & Reports
    # ------------------------------------------------------------------
    def test_headless_ci_admission_gate_exit_codes_and_reports(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "ci_model.pth", seed=5)
        rec = self.gateway.register_model(
            model_id="ci-model-v1",
            name="RAM++ CI",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "ci"},
        )
        report_dir = self.tmp_dir / "ci_reports"

        # Without evidence -> exit_code 1 (DENY)
        fail_res = run_headless_admission_gate(
            store_dir=self.store_dir,
            model_id=rec.model_id,
            issue_if_eligible=True,
            output_dir=report_dir,
        )
        self.assertEqual(fail_res["exit_code"], 1)
        self.assertFalse(fail_res["allowed"])
        self.assertTrue((report_dir / "blue_team_admission_report.json").is_file())
        self.assertTrue((report_dir / "blue_team_admission_report.md").is_file())

        # With valid bound evidence & --issue-if-eligible -> exit_code 0 (ADMIT)
        self.gateway.bind_evidence(_make_evidence(rec.model_id, rec.version, rec.sha256, status="PASS"))
        code = ci_gate_main([
            "--store-dir", str(self.store_dir),
            "--model-id", rec.model_id,
            "--issue-if-eligible",
            "--output-dir", str(report_dir),
        ])
        self.assertEqual(code, 0)

        # Missing model -> exit_code 2 (ERROR)
        err_code = ci_gate_main(["--store-dir", str(self.store_dir), "--model-id", "does-not-exist"])
        self.assertEqual(err_code, 2)

    # ------------------------------------------------------------------
    # 5. All 5 Industrial Demonstration Scenarios & Integration Contract
    # ------------------------------------------------------------------
    def test_industrial_demonstration_all_five_scenarios_pass(self) -> None:
        demo_res = run_industrial_demonstration(
            demo_root=self.tmp_dir / "demo_art",
            store_dir=self.tmp_dir / "demo_store",
        )
        self.assertTrue(demo_res["all_passed"], f"Demo scenarios failed: {demo_res}")
        self.assertEqual(len(demo_res["scenarios"]), 5)
        for s in demo_res["scenarios"]:
            self.assertTrue(s["passed"], f"Scenario failed: {s}")

        # Verify downstream Blue Team integration contract on demo store
        demo_gw = AdmissionGateway(store=BlueTeamStore(store_dir=demo_res["store_dir"]))
        ctx = demo_gw.get_admission_context("demo-trusted-rampp-v1")
        self.assertTrue(ctx["registered"])
        self.assertTrue(ctx["admitted"])
        self.assertIsNotNone(ctx["passport"])
        self.assertIn("semantic_security_firewall", ctx["downstream_hooks"])
        self.assertIn("incident_containment_recovery", ctx["downstream_hooks"])
        self.assertIn("cryptographically_verified_predictions", ctx["downstream_hooks"])

    # ------------------------------------------------------------------
    # 6. Backend RBAC, Policy Reverification & Environment Isolation
    # ------------------------------------------------------------------
    def test_backend_rbac_rejects_unprivileged_tokens_even_with_spoofed_actor(self) -> None:
        strict_gw = AdmissionGateway(store=self.store, secret_key="rbac-secret", strict_auth=True)
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "rbac.pth", seed=6)
        rec = strict_gw.register_model(
            model_id="rbac-m1",
            name="RAM++ RBAC",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "verified-ci"},
        )
        strict_gw.bind_evidence(_make_evidence(rec.model_id, rec.version, rec.sha256, status="PASS"))

        viewer_tok = strict_gw.authority.issue_token(subject="viewer", role=Role.VIEWER)
        op_tok = strict_gw.authority.issue_token(subject="op", role=Role.OPERATOR)
        officer_tok = strict_gw.authority.issue_token(subject="officer", role=Role.SECURITY_OFFICER)

        # Missing token or Operator token cannot issue passport even with actor="security_officer"
        with self.assertRaises(AuthorizationError):
            strict_gw.issue_passport(rec.model_id, actor="security_officer")
        with self.assertRaises(AuthorizationError):
            strict_gw.issue_passport(rec.model_id, actor="security_officer", auth_token=op_tok)

        # Officer token succeeds
        passport = strict_gw.issue_passport(rec.model_id, auth_token=officer_tok)

        # Viewer/Operator cannot revoke or update policy
        with self.assertRaises(AuthorizationError):
            strict_gw.revoke_passport(passport.passport_id, reason="test", auth_token=viewer_tok)
        with self.assertRaises(AuthorizationError):
            strict_gw.update_policy(AdmissionPolicy(), auth_token=op_tok)

    def test_policy_update_triggers_reverification_and_environment_isolation(self) -> None:
        ckpt = _create_isolated_safe_checkpoint(self.art_dir / "pol.pth", seed=7)
        rec = self.gateway.register_model(
            model_id="pol-m1",
            name="RAM++ Policy",
            version="1.0.0",
            checkpoint_path=ckpt,
            provenance={"source": "verified-ci"},
            is_demo_artifact=True,
        )
        self.gateway.bind_evidence(
            _make_evidence(
                rec.model_id,
                rec.version,
                rec.sha256,
                status="PASS",
                metrics={"semantic_consistency": 35.0, "fgsm_retention": 60.0},
            )
        )
        self.gateway.issue_passport(rec.model_id)

        # Demo/research artifact must be blocked from production inference, allowed in research_sandbox
        prod_dec = self.gateway.authorize_inference(model_id=rec.model_id, target_environment="production")
        self.assertFalse(prod_dec.allowed)
        self.assertEqual(prod_dec.verdict, "DENY")

        sbx_dec = self.gateway.authorize_inference(model_id=rec.model_id, target_environment="research_sandbox")
        self.assertTrue(sbx_dec.allowed)

        # Tightening policy must trigger automatic reverification and demote model
        tighter = AdmissionPolicy(min_pgd_semantic_consistency=70.0)
        reverify = self.gateway.update_policy(tighter)
        self.assertIn(rec.model_id, reverify["demoted"])

        after_dec = self.gateway.authorize_inference(model_id=rec.model_id, target_environment="research_sandbox")
        self.assertFalse(after_dec.allowed)

    def test_cached_ram_loader_blocks_immediately_on_revocation(self) -> None:
        import model.ram_loader as ram_loader

        ckpt_cached = _create_isolated_safe_checkpoint(self.art_dir / "cached_ram.pth", seed=88)
        rec_c = self.gateway.register_model(
            model_id="cached-ram-v1",
            name="RAM++ Cached",
            version="1.0.0",
            checkpoint_path=ckpt_cached,
            provenance={"source": "verified-release"},
        )
        self.gateway.bind_evidence(_make_evidence(rec_c.model_id, rec_c.version, rec_c.sha256, status="PASS"))
        pass_c = self.gateway.issue_passport(rec_c.model_id)
        enforce_checkpoint_admission(ckpt_cached, gateway=self.gateway)
        self.gateway.revoke_passport(pass_c.passport_id, reason="Revoked while cached")
        old_env = os.environ.get("MODELSHIELD_BLUE_TEAM_DIR")
        os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = str(self.store_dir)
        reset_cached_gateway()
        try:
            with self.assertRaises(AdmissionDeniedError):
                ram_loader.load_ram_model(checkpoint_path=ckpt_cached)
        finally:
            if old_env is None:
                os.environ.pop("MODELSHIELD_BLUE_TEAM_DIR", None)
            else:
                os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = old_env
            reset_cached_gateway()

    def test_security_clearance_challenge_all_five_missions(self) -> None:
        chal = SecurityClearanceChallenge(base_dir=self.tmp_dir / "challenge")
        for mission in MISSIONS:
            for step in mission["steps"]:
                chal.execute_step(mission["id"], step["id"])
            st_m = chal.get_mission_state(mission["id"])
            self.assertTrue(st_m.get("completed"), f"Mission did not complete: {mission['id']} -> {st_m}")

    # ------------------------------------------------------------------
    # 7. Streamlit Clearance Center & Challenge UI Integration Smoke Check
    # ------------------------------------------------------------------
    def test_gateway_inference_requires_image_and_accepts_webp(self) -> None:
        from PIL import Image
        from streamlit.testing.v1 import AppTest

        checkpoint = _create_isolated_safe_checkpoint(self.art_dir / "ui_upload.pth", seed=99)
        self.gateway.register_model(
            model_id="ui-upload",
            name="Upload Test",
            version="1.0.0",
            checkpoint_path=checkpoint,
            provenance={"source": "verified-ci"},
        )
        image_path = self.art_dir / "phone.webp"
        Image.new("RGB", (4, 3), color=(200, 30, 20)).save(image_path, "WEBP", lossless=True)
        invalid_path = self.art_dir / "invalid.webp"
        invalid_path.write_bytes(b"not an image")
        upload = {"path": None, "types": None}

        def fake_uploader(*args, **kwargs):
            upload["types"] = kwargs.get("type")
            return upload["path"]

        result = {"passport_id": "test", "latency_ms": 1, "output": {"tags": ["phone"]}}
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict(os.environ, {"MODELSHIELD_BLUE_TEAM_DIR": str(self.store_dir)}), \
             patch("streamlit.file_uploader", side_effect=fake_uploader), \
             patch.object(AdmissionGateway, "run_protected_inference", return_value=result) as inference:
            reset_cached_gateway()
            try:
                app = AppTest.from_file(str(app_path)).run(timeout=60)
                app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=60)
                app.sidebar.radio[0].set_value("Security Passport & Gateway").run(timeout=60)
                self.assertIn("webp", upload["types"])

                app.button(key="cc_run_inf").click().run(timeout=60)
                self.assertTrue(any("Upload a PNG, JPEG, or WebP" in e.value for e in app.error))
                inference.assert_not_called()

                upload["path"] = image_path
                app.button(key="cc_run_inf").click().run(timeout=60)
                self.assertFalse(app.exception)
                inference.assert_called_once()
                supplied = inference.call_args.kwargs["image"]
                self.assertEqual(supplied.size, (4, 3))
                self.assertEqual(supplied.getpixel((0, 0)), (200, 30, 20))
                self.assertTrue(any("phone" in m.value for m in app.markdown))

                upload["path"] = invalid_path
                app.button(key="cc_run_inf").click().run(timeout=60)
                self.assertTrue(any("Inference error:" in e.value for e in app.error))
                inference.assert_called_once()
            finally:
                reset_cached_gateway()

    def test_streamlit_blue_team_workspace_renders_cleanly(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        old_env = os.environ.get("MODELSHIELD_BLUE_TEAM_DIR")
        os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = str(self.store_dir)
        reset_cached_gateway()
        try:
            app = AppTest.from_file(str(app_path)).run(timeout=60)
            self.assertFalse(app.exception)
            app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=60)
            self.assertFalse(app.exception)
            workspaces = app.sidebar.radio[0].options
            self.assertIn("Security Passport & Gateway", workspaces)

            app.sidebar.radio[0].set_value("Security Passport & Gateway").run(timeout=60)
            self.assertFalse(app.exception)

            # Populate store with a registered model + evidence + passport so all visual components render real data
            ckpt_ui = _create_isolated_safe_checkpoint(self.art_dir / "ui_vis.pth", seed=99)
            rec_ui = self.gateway.register_model(
                model_id="ui-vis-m1",
                name="RAM++ Visual Check",
                version="1.0.0",
                checkpoint_path=ckpt_ui,
                provenance={"source": "verified-ci"},
            )
            self.gateway.bind_evidence(_make_evidence(rec_ui.model_id, rec_ui.version, rec_ui.sha256, status="PASS"))
            self.gateway.issue_passport(rec_ui.model_id)

            app.sidebar.radio[0].set_value("Security Passport & Gateway").run(timeout=60)
            self.assertFalse(app.exception)

            # Switch across Evidence Network & Integrity, Security Analytics, and Policy views cleanly
            app.radio(key="cc_drill_view").set_value("🧬 Evidence Network & Artifact Integrity").run(timeout=60)
            self.assertFalse(app.exception)
            app.radio(key="cc_drill_view").set_value("📊 Security Analytics").run(timeout=60)
            self.assertFalse(app.exception)
            app.radio(key="cc_drill_view").set_value("⚙️ Registry, Policy & Audit").run(timeout=60)
            self.assertFalse(app.exception)

            # Switch to Security Clearance Challenge mode and run Mission 01 Step 1
            app.radio(key="bt_workspace_mode").set_value("🎯 Security Clearance Challenge").run(timeout=60)
            self.assertFalse(app.exception)
            step_btn = next(b for b in app.button if "Register & Scan Artifact" in b.label)
            step_btn.click().run(timeout=60)
            self.assertFalse(app.exception)
        finally:
            if old_env is None:
                os.environ.pop("MODELSHIELD_BLUE_TEAM_DIR", None)
            else:
                os.environ["MODELSHIELD_BLUE_TEAM_DIR"] = old_env
            reset_cached_gateway()


if __name__ == "__main__":
    unittest.main()
