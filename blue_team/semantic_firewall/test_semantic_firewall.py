"""
Comprehensive Unit Tests for the ModelShield Semantic Security Firewall.

Covers all 18 original scenarios plus all 15+ reliability, audit, timezone,
and ZIP batch processing scenarios independently of Streamlit.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
import zipfile
from datetime import timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from blue_team.semantic_firewall.batch import ZipSecurityError, inspect_zip_archive
from blue_team.semantic_firewall.engine import SemanticSecurityFirewall
from blue_team.semantic_firewall.image_validation import validate_image_input
from blue_team.semantic_firewall.policy import resolve_conflicting_decisions
from blue_team.semantic_firewall.schemas import (
    FinalOutcome,
    PolicyRule,
    RequestDecision,
    RuleDecision,
)
from blue_team.semantic_firewall.storage import StoragePersistenceError, _atomic_write_json
from blue_team.semantic_firewall.time_utils import format_local_timestamp, parse_utc_timestamp


def _make_png_bytes(width: int = 64, height: int = 64, fmt: str = "PNG", color=(40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class TestSemanticSecurityFirewall(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.fw = SemanticSecurityFirewall(storage_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    # 1. Valid image acceptance
    def test_01_valid_image_acceptance(self):
        raw = _make_png_bytes(128, 128, "PNG")
        res = validate_image_input(raw, filename="test.png")
        self.assertTrue(res.valid)
        self.assertIsNone(res.error)
        self.assertEqual(res.format, "PNG")
        self.assertEqual((res.width, res.height), (128, 128))
        self.assertEqual(len(res.sha256), 64)
        self.assertIsNotNone(res.rgb_image)

    # 2. Invalid image rejection
    def test_02_invalid_corrupted_image_rejection(self):
        raw = b"not-a-valid-image-payload-12345"
        res = validate_image_input(raw, filename="fake.png")
        self.assertFalse(res.valid)
        self.assertIsNotNone(res.error)
        self.assertIsNone(res.rgb_image)

    # 3. Unsupported file rejection
    def test_03_unsupported_format_rejection(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64)).save(buf, format="GIF")
        res = validate_image_input(buf.getvalue(), filename="anim.gif")
        self.assertFalse(res.valid)
        self.assertIn("Unsupported image format", res.error or "")

    # 4. Oversized file rejection
    def test_04_oversized_file_rejection(self):
        raw = _make_png_bytes(64, 64)
        res = validate_image_input(raw, filename="big.png", max_file_size_bytes=10)
        self.assertFalse(res.valid)
        self.assertIn("exceeds limit", res.error or "")

    # 5. Correct ALLOW decision
    def test_05_correct_allow_decision(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="cat.png", infer_fn=lambda img: ("cat | animal | pet", "")
        )
        self.assertEqual(fw_res.final_decision, RequestDecision.ALLOW)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.ALLOWED)
        self.assertEqual(fw_res.released_tags, ["animal", "cat", "pet"])
        self.assertEqual(fw_res.held_tags, [])
        self.assertEqual(fw_res.blocked_tags, [])

    # 6. Correct HOLD decision
    def test_06_correct_hold_decision(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="smoke.png", infer_fn=lambda img: ("smoke", "")
        )
        self.assertEqual(fw_res.final_decision, RequestDecision.REVIEW_REQUIRED)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.HELD)
        self.assertEqual(fw_res.held_tags, ["smoke"])
        self.assertEqual(fw_res.released_tags, [])

    # 7. Correct BLOCK decision
    def test_07_correct_block_decision(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="weapon.png", infer_fn=lambda img: ("cat | weapon", "")
        )
        self.assertEqual(fw_res.final_decision, RequestDecision.BLOCK)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.BLOCKED)
        self.assertEqual(fw_res.blocked_tags, ["weapon"])
        self.assertEqual(fw_res.released_tags, [])

    # 8. Conflicting-rule precedence (BLOCK > HOLD > ALLOW)
    def test_08_conflicting_rule_precedence(self):
        self.assertEqual(
            resolve_conflicting_decisions([RuleDecision.ALLOW, RuleDecision.HOLD]),
            RuleDecision.HOLD,
        )
        self.assertEqual(
            resolve_conflicting_decisions([RuleDecision.ALLOW, RuleDecision.HOLD, RuleDecision.BLOCK]),
            RuleDecision.BLOCK,
        )
        overrides = {
            "smoke": [PolicyRule("smoke", RuleDecision.BLOCK, "Override block")],
        }
        _, held, blocked, released, dec, _, _ = self.fw.policy_engine.evaluate_tags(
            ["cat", "smoke"], override_rules=overrides
        )
        self.assertEqual(dec, RequestDecision.BLOCK)
        self.assertEqual(blocked, ["smoke"])
        self.assertEqual(held, [])
        self.assertEqual(released, [])

    # 9. Mixed allowed and held tags
    def test_09_mixed_allowed_and_held_tags(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="kitchen.png", infer_fn=lambda img: ("apple | knife | table", "")
        )
        self.assertEqual(fw_res.final_decision, RequestDecision.REVIEW_REQUIRED)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.HELD)
        self.assertEqual(fw_res.allowed_tags, ["apple", "table"])
        self.assertEqual(fw_res.held_tags, ["knife"])
        # Strict image-level enforcement: no partial release when image is HELD
        self.assertEqual(fw_res.released_tags, [])

    # 10. Held tags not appearing in released predictions
    def test_10_held_tags_excluded_from_released(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="fire.png", infer_fn=lambda img: ("fire | forest | tree", "")
        )
        self.assertNotIn("fire", fw_res.released_tags)
        self.assertIn("fire", fw_res.held_tags)

    # 11. Blocked tags not appearing in released predictions
    def test_11_blocked_tags_excluded_from_released(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="gun.png", infer_fn=lambda img: ("gun | table", "")
        )
        self.assertNotIn("gun", fw_res.released_tags)
        self.assertEqual(fw_res.released_tags, [])

    # 12. Human review approval
    def test_12_human_review_approval(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="knife.png", infer_fn=lambda img: ("apple | knife", "")
        )
        updated = self.fw.review_held_tag(
            fw_res.event_id, "knife", approve=True, reason="Culinary context verified", reviewer="alice"
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated.original_tags, ["apple", "knife"])
        self.assertEqual(updated.initial_decision, RequestDecision.REVIEW_REQUIRED.value)
        self.assertEqual(updated.held_tags, [])
        self.assertIn("knife", updated.released_tags)
        self.assertEqual(updated.final_outcome, FinalOutcome.ALLOWED.value)
        self.assertEqual(len(updated.review_actions), 1)
        self.assertEqual(updated.review_actions[0].action, "APPROVE")
        self.assertEqual(updated.review_actions[0].final_decision, "APPROVED_ALLOW")

    # 13. Human review rejection (preserves initial HOLD + marks PARTIALLY_ALLOWED when other tags released)
    def test_13_human_review_rejection(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="knife.png", infer_fn=lambda img: ("apple | knife", "")
        )
        updated = self.fw.review_held_tag(
            fw_res.event_id, "knife", approve=False, reason="Policy violation confirmed", reviewer="bob"
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated.original_tags, ["apple", "knife"])
        self.assertEqual(updated.initial_decision, RequestDecision.REVIEW_REQUIRED.value)
        self.assertEqual(updated.initially_held_tags, ["knife"])
        self.assertEqual(updated.held_tags, [])
        self.assertIn("knife", updated.blocked_tags)
        self.assertIn("knife", updated.rejected_tags)
        self.assertEqual(updated.released_tags, [])
        self.assertEqual(updated.final_outcome, FinalOutcome.BLOCKED.value)
        self.assertEqual(updated.review_actions[0].action, "REJECT")
        self.assertEqual(updated.review_actions[0].final_decision, "REJECTED_BLOCK")

    # 14. Event logging (SHA-256 & no image bytes)
    def test_14_event_logging_and_export(self):
        raw = _make_png_bytes()
        val_res, fw_res = self.fw.inspect_and_enforce(
            raw, filename="cat.png", infer_fn=lambda img: ("cat", "")
        )
        events = self.fw.get_events()
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev.event_id, fw_res.event_id)
        self.assertEqual(ev.input_hash, val_res.sha256)
        exported_json = json.loads(self.fw.logger.export_json(events))
        self.assertEqual(len(exported_json), 1)
        self.assertNotIn("rgb_image", exported_json[0])
        exported_csv = self.fw.logger.export_csv(events)
        self.assertIn(ev.event_id, exported_csv)

    # 15. Policy persistence and reload
    def test_15_policy_persistence_and_reload(self):
        self.fw.add_or_update_rule("drone", RuleDecision.HOLD, "Aerial device review")
        reloaded = SemanticSecurityFirewall(storage_dir=self.tmp_dir.name)
        profile = reloaded.get_active_profile()
        self.assertIn("drone", profile.rules)
        self.assertEqual(profile.rules["drone"].decision, RuleDecision.HOLD)

    # 16. Inference failure handling (fail-closed)
    def test_16_inference_failure_fails_closed(self):
        raw = _make_png_bytes()

        def _boom(_img):
            raise RuntimeError("CUDA failure")

        _, fw_res = self.fw.inspect_and_enforce(raw, filename="cat.png", infer_fn=_boom)
        self.assertEqual(fw_res.final_decision, RequestDecision.ERROR)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.ERROR)
        self.assertEqual(fw_res.released_tags, [])
        self.assertIsNotNone(fw_res.error)

    # 17. Empty prediction handling
    def test_17_empty_prediction_handling(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="blank.png", infer_fn=lambda img: ("", "")
        )
        self.assertEqual(fw_res.final_decision, RequestDecision.ALLOW)
        self.assertEqual(fw_res.final_outcome, FinalOutcome.ALLOWED)
        self.assertEqual(fw_res.original_tags, [])
        self.assertEqual(fw_res.released_tags, [])

    # 18. No fabricated confidence values
    def test_18_no_fabricated_confidence_values(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="cat.png", infer_fn=lambda img: ("cat | pet", "")
        )
        d = fw_res.to_dict()
        serialized = json.dumps(d).lower()
        self.assertNotIn("confidence", serialized)
        self.assertNotIn("probability", serialized)

    # ── New Reliability, Audit, Timezone & Batch Tests ───────────────────────

    # 19. Rejecting one held tag on a 13-tag image blocks the entire image (no partial release)
    def test_19_partially_released_after_rejection(self):
        raw = _make_png_bytes()
        tags = " | ".join(f"tag{i}" for i in range(12)) + " | knife"
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="twelve.png", infer_fn=lambda img: (tags, "")
        )
        updated = self.fw.review_held_tag(
            fw_res.event_id, "knife", approve=False, reason="Unsafe object", reviewer="op1"
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated.released_tags, [])
        self.assertEqual(updated.rejected_tags, ["knife"])
        self.assertEqual(updated.final_outcome, FinalOutcome.BLOCKED.value)
        self.assertEqual(updated.initial_evaluation.initial_decision, RequestDecision.REVIEW_REQUIRED.value)
        self.assertEqual(updated.final_disposition.final_outcome, FinalOutcome.BLOCKED.value)

    # 20. Dashboard totals match persisted records (Total = ALLOWED + HELD + BLOCKED + ERROR)
    def test_20_dashboard_totals_reconcile_with_persisted_records(self):
        raw = _make_png_bytes()
        # 1. ALLOWED
        self.fw.inspect_and_enforce(raw, "a.png", infer_fn=lambda img: ("cat", ""))
        # 2. HELD
        self.fw.inspect_and_enforce(raw, "b.png", infer_fn=lambda img: ("smoke", ""))
        # 3. BLOCKED (via review rejection)
        _, rej_res = self.fw.inspect_and_enforce(raw, "c.png", infer_fn=lambda img: ("apple | knife", ""))
        self.fw.review_held_tag(rej_res.event_id, "knife", approve=False, reviewer="op")
        # 4. BLOCKED (by policy)
        self.fw.inspect_and_enforce(raw, "d.png", infer_fn=lambda img: ("weapon", ""))
        # 5. ERROR (must NOT be counted as BLOCKED)
        self.fw.inspect_and_enforce(b"bad", "e.png", infer_fn=lambda img: ("cat", ""))

        health = self.fw.get_health()
        self.assertEqual(health.total_requests, 5)
        self.assertEqual(health.allowed_requests, 1)
        self.assertEqual(health.held_requests, 1)
        self.assertEqual(health.blocked_requests, 2)
        self.assertEqual(health.error_requests, 1)
        self.assertEqual(
            health.total_requests,
            health.allowed_requests
            + health.held_requests
            + health.blocked_requests
            + health.error_requests,
        )

    # 21. UTC to local timezone conversion & chronological sorting
    def test_21_utc_to_local_timezone_conversion(self):
        utc_ts = "2026-12-02T10:00:00+00:00"
        ist_tz = timezone(timedelta(hours=5, minutes=30), name="IST")
        formatted = format_local_timestamp(utc_ts, local_tz=ist_tz)
        self.assertIn("2026-12-02 15:30:00", formatted)
        self.assertIn("IST", formatted)
        parsed = parse_utc_timestamp(utc_ts)
        self.assertEqual(parsed.tzinfo, timezone.utc)

    # 22. ZIP extraction security (traversal, nested ZIP, max count)
    def test_22_zip_extraction_security(self):
        img = _make_png_bytes()
        traversal_zip = _make_zip_bytes({"../evil.png": img})
        res_trav = inspect_zip_archive(traversal_zip)
        self.assertFalse(res_trav.valid)
        self.assertIn("path traversal", res_trav.error.lower())

        nested_zip = _make_zip_bytes({"inner.zip": _make_zip_bytes({"a.png": img})})
        res_nested = inspect_zip_archive(nested_zip)
        self.assertFalse(res_nested.valid)
        self.assertIn("nested", res_nested.error.lower())

        disguised_zip = _make_zip_bytes({"sneaky.png": b"PK\x03\x04fakezip"})
        res_disguised = inspect_zip_archive(disguised_zip)
        self.assertFalse(res_disguised.valid)

        too_many = _make_zip_bytes({f"img_{i}.png": img for i in range(5)})
        res_limit = inspect_zip_archive(too_many, max_images=3)
        self.assertFalse(res_limit.valid)
        self.assertIn("exceeds", res_limit.error.lower())

    # 23. Unsupported files inside a ZIP are skipped cleanly
    def test_23_unsupported_files_inside_zip(self):
        img = _make_png_bytes()
        zbytes = _make_zip_bytes({
            "photo.png": img,
            "notes.txt": b"hello",
            "script.sh": b"echo hi",
        })
        summary, results = self.fw.run_zip_batch(
            zbytes, "mixed.zip", infer_fn=lambda im: ("cat", "")
        )
        self.assertEqual(summary.supported_count, 1)
        self.assertEqual(len(summary.unsupported_files), 2)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].final_outcome, FinalOutcome.ALLOWED)

    # 24. Duplicate image handling in batch
    def test_24_duplicate_image_handling(self):
        img = _make_png_bytes()
        zbytes = _make_zip_bytes({
            "dup1.png": img,
            "sub/dup2.png": img,
        })
        summary, results = self.fw.run_zip_batch(
            zbytes, "dups.zip", infer_fn=lambda im: ("cat", "")
        )
        self.assertEqual(summary.processed_count, 2)
        self.assertEqual(len({r.request_id for r in results}), 2)
        self.assertEqual(len({r.event_id for r in results}), 2)

    # 25. Partially failed batch (continues on error, reconciles totals)
    def test_25_partially_failed_batch(self):
        zbytes = _make_zip_bytes({
            "good.png": _make_png_bytes(),
            "corrupt.jpg": b"not-a-real-jpeg",
            "blocked.png": _make_png_bytes(color=(10, 20, 30)),
        })

        def _infer(im):
            # Distinguish by pixel color
            px = im.getpixel((0, 0))
            if px[0] == 10:
                return ("weapon", "")
            return ("cat", "")

        summary, results = self.fw.run_zip_batch(zbytes, "partial.zip", infer_fn=_infer)
        self.assertEqual(summary.processed_count, 3)
        self.assertEqual(summary.error_count, 1)
        outcomes = {r.filename: r.final_outcome for r in results}
        self.assertEqual(outcomes["good.png"], FinalOutcome.ALLOWED)
        self.assertEqual(outcomes["corrupt.jpg"], FinalOutcome.ERROR)
        self.assertEqual(outcomes["blocked.png"], FinalOutcome.BLOCKED)

    # 26. Batch CSV and JSON export
    def test_26_batch_csv_and_json_export(self):
        zbytes = _make_zip_bytes({"one.png": _make_png_bytes()})
        summary, _ = self.fw.run_zip_batch(zbytes, "exp.zip", infer_fn=lambda im: ("cat", ""))
        events = self.fw.get_batch_events(summary.batch_id)
        csv_text = self.fw.logger.export_batch_csv(summary, events)
        json_obj = json.loads(self.fw.logger.export_batch_json(summary, events))
        self.assertIn(summary.batch_id, csv_text)
        self.assertIn(events[0].request_id, csv_text)
        self.assertEqual(json_obj["batch"]["batch_id"], summary.batch_id)
        self.assertEqual(json_obj["events"][0]["request_id"], events[0].request_id)
        self.assertTrue(json_obj["events"][0]["timestamp"].endswith("+00:00"))

    # 27. Human review of a batch item without restarting the batch
    def test_27_human_review_of_batch_item_without_restarting_batch(self):
        call_count = 0

        def _counting_infer(im):
            nonlocal call_count
            call_count += 1
            return ("apple | knife", "")

        zbytes = _make_zip_bytes({"item1.png": _make_png_bytes(), "item2.png": _make_png_bytes()})
        summary, _ = self.fw.run_zip_batch(zbytes, "rev_batch.zip", infer_fn=_counting_infer)
        self.assertEqual(call_count, 2)

        batch_events = self.fw.get_batch_events(summary.batch_id)
        target = next(e for e in batch_events if e.filename == "item1.png")
        updated = self.fw.review_held_tag(
            target.event_id, "knife", approve=True, reason="Kitchen knife", reviewer="alice"
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated.batch_id, summary.batch_id)
        self.assertEqual(updated.final_outcome, FinalOutcome.ALLOWED.value)
        # Inference was NEVER re-run during human review
        self.assertEqual(call_count, 2)

    # ── Windows Atomic Persistence & Concurrency Tests ───────────────────────

    # 28. Transient PermissionError followed by successful replacement
    def test_28_transient_permission_error_retries_and_succeeds(self):
        target = Path(self.tmp_dir.name) / "transient.json"
        real_replace = os.replace
        attempts = {"count": 0}

        def _flaky_replace(src, dst):
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise PermissionError(5, "Access is denied", src, dst)
            return real_replace(src, dst)

        with patch("blue_team.semantic_firewall.storage.os.replace", side_effect=_flaky_replace):
            _atomic_write_json(target, {"ok": True}, max_retries=5, base_delay_s=0.001)

        self.assertEqual(attempts["count"], 3)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})
        leftover_tmps = list(Path(self.tmp_dir.name).glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    # 29. Persistent replacement failure preserves existing data and cleans up temp files
    def test_29_persistent_permission_error_preserves_existing_data(self):
        raw = _make_png_bytes()
        self.fw.inspect_and_enforce(raw, filename="first.png", infer_fn=lambda im: ("cat", ""))
        before = self.fw.get_events()
        self.assertEqual(len(before), 1)

        def _always_fail(src, dst):
            raise PermissionError(5, "Access is denied", src, dst)

        with patch("blue_team.semantic_firewall.storage.os.replace", side_effect=_always_fail):
            with self.assertRaises(StoragePersistenceError):
                self.fw.inspect_and_enforce(raw, filename="second.png", infer_fn=lambda im: ("dog", ""))

        # Existing audit record must remain intact
        after = self.fw.get_events()
        self.assertEqual(len(after), 1)
        self.assertEqual(after[0].event_id, before[0].event_id)
        leftover_tmps = list(Path(self.tmp_dir.name).glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    # 30. Concurrent event writes do not lose events or collide on temp files
    def test_30_concurrent_event_writes(self):
        raw = _make_png_bytes()
        errors = []

        def _worker(idx: int):
            try:
                self.fw.inspect_and_enforce(
                    raw,
                    filename=f"concurrent_{idx}.png",
                    infer_fn=lambda im: ("cat", ""),
                )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        events = self.fw.get_events()
        self.assertEqual(len(events), 10)
        leftover_tmps = list(Path(self.tmp_dir.name).glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    # 31. Batch processing with repeated event writes
    def test_31_batch_processing_repeated_event_writes(self):
        entries = {f"img_{i}.png": _make_png_bytes(color=(i * 10 % 255, 100, 150)) for i in range(10)}
        zbytes = _make_zip_bytes(entries)
        summary, results = self.fw.run_zip_batch(
            zbytes, "repeated_writes.zip", infer_fn=lambda im: ("cat | tree", "")
        )
        self.assertEqual(summary.processed_count, 10)
        self.assertEqual(len(results), 10)
        self.assertEqual(len(self.fw.get_batch_events(summary.batch_id)), 10)
        leftover_tmps = list(Path(self.tmp_dir.name).glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    # ── Priority 2 & 3: Custom BLOCK Rules & Visual Review Storage Tests ─────

    # 32. Custom BLOCK rule ('dark' -> BLOCK) with case variants & persistence
    def test_32_custom_block_rule_dark_and_case_variants(self):
        self.fw.add_or_update_rule("dark", RuleDecision.BLOCK, "Dark imagery blocked")
        reloaded = SemanticSecurityFirewall(storage_dir=self.tmp_dir.name)
        raw = _make_png_bytes()

        for variant in ("dark | object", "DARK | object", "Dark | object", "  DaRk  | object"):
            _, fw_res = reloaded.inspect_and_enforce(
                raw, filename="dark_test.png", infer_fn=lambda im, v=variant: (v, "")
            )
            self.assertEqual(fw_res.final_decision, RequestDecision.BLOCK)
            self.assertEqual(fw_res.final_outcome, FinalOutcome.BLOCKED)
            self.assertIn("dark", fw_res.blocked_tags)
            self.assertEqual(fw_res.released_tags, [])
            # BLOCK decision cannot be reversed through ordinary human approval
            self.assertIsNone(
                reloaded.review_held_tag(fw_res.event_id, "dark", approve=True, reviewer="op")
            )

    # 33. BLOCK rule conflicts (vs ALLOW and HOLD) & profile switching
    def test_33_block_rule_conflicts_and_profile_switching(self):
        self.fw.set_active_profile("strict_review")
        self.fw.add_or_update_rule("dark", RuleDecision.BLOCK, "Blocked in strict")
        raw = _make_png_bytes()
        _, strict_res = self.fw.inspect_and_enforce(
            raw, filename="strict.png", infer_fn=lambda im: ("dark | object", "")
        )
        self.assertEqual(strict_res.final_outcome, FinalOutcome.BLOCKED)
        self.assertEqual(strict_res.released_tags, [])

        # Switch to permissive_audit: BLOCK still blocks the entire image (no partial release)
        self.fw.set_active_profile("permissive_audit")
        self.fw.add_or_update_rule("dark", RuleDecision.BLOCK, "Blocked tag only")
        _, perm_res = self.fw.inspect_and_enforce(
            raw, filename="perm.png", infer_fn=lambda im: ("dark | object", "")
        )
        self.assertIn("dark", perm_res.blocked_tags)
        self.assertEqual(perm_res.released_tags, [])
        self.assertEqual(perm_res.final_outcome, FinalOutcome.BLOCKED)

    # 34. Controlled local review image storage, tag_reasons, and human_approved_tags
    def test_34_controlled_review_image_storage_and_audit_tags(self):
        raw = _make_png_bytes(80, 80)
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="kitchen_scene.png", infer_fn=lambda im: ("apple | knife", "")
        )
        events = self.fw.get_events()
        ev = events[0]
        self.assertIsNotNone(ev.image_ref)
        self.assertIn("knife", ev.tag_reasons)
        loaded_img = self.fw.storage.load_review_image(ev.image_ref)
        self.assertIsNotNone(loaded_img)
        self.assertEqual(loaded_img.size, (80, 80))
        # Missing or unsafe image_ref returns None (never substitutes another image)
        self.assertIsNone(self.fw.storage.load_review_image("../secret.png"))
        self.assertIsNone(self.fw.storage.load_review_image("nonexistent.png"))

        updated = self.fw.review_held_tag(
            ev.event_id, "knife", approve=True, reason="Verified safe", reviewer="alice"
        )
        self.assertEqual(updated.human_approved_tags, ["knife"])
        self.assertEqual(updated.rejected_tags, [])
        self.assertEqual(updated.final_outcome, FinalOutcome.ALLOWED.value)

    # ── Image Preview Quality, Multi-Review Audit & Counter Reconciliation ──

    # 35. Original image preservation, EXIF orientation, transparency & formats
    def test_35_original_image_preservation_exif_and_formats(self):
        for fmt in ("JPEG", "PNG", "WEBP", "BMP"):
            raw = _make_png_bytes(120, 80, fmt=fmt)
            _, fw_res = self.fw.inspect_and_enforce(
                raw, filename=f"sample.{fmt.lower()}", infer_fn=lambda im: ("cat", "")
            )
            ev = next(e for e in self.fw.get_events() if e.event_id == fw_res.event_id)
            loaded = self.fw.storage.load_review_image(ev.image_ref)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.size, (120, 80))

        # EXIF orientation=6 (rotated 90 deg) on a 100x60 JPEG -> transposed to 60x100
        img = Image.new("RGB", (100, 60), color=(200, 50, 50))
        exif = img.getexif()
        exif[274] = 6  # Orientation: Rotate 90 CW
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        _, exif_res = self.fw.inspect_and_enforce(
            buf.getvalue(), filename="exif.jpg", infer_fn=lambda im: ("cat", "")
        )
        ev_exif = next(e for e in self.fw.get_events() if e.event_id == exif_res.event_id)
        loaded_exif = self.fw.storage.load_review_image(ev_exif.image_ref)
        self.assertIsNotNone(loaded_exif)
        self.assertEqual(loaded_exif.size, (60, 100))

    # 36. Multiple reviews on one request append unique audit events without overwriting
    def test_36_multiple_reviews_append_unique_audit_events(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="multi.png", infer_fn=lambda im: ("apple | knife | smoke", "")
        )
        rev1 = self.fw.review_held_tag(
            fw_res.event_id, "knife", approve=False, reason="Sharp", reviewer="alice"
        )
        rev2 = self.fw.review_held_tag(
            fw_res.event_id, "smoke", approve=True, reason="Steam only", reviewer="bob"
        )
        self.assertIsNotNone(rev1)
        self.assertIsNotNone(rev2)
        self.assertNotEqual(fw_res.event_id, rev1.event_id)
        self.assertNotEqual(rev1.event_id, rev2.event_id)

        all_events = self.fw.get_events()
        req_events = [e for e in all_events if e.request_id == fw_res.request_id]
        self.assertEqual(len(req_events), 3)  # 1 INFERENCE + 2 HUMAN_REVIEW
        self.assertEqual(len({e.event_id for e in req_events}), 3)

    # 37. Dashboard counters reconcile by unique request_id across reviews
    def test_37_dashboard_counters_reconcile_across_multiple_reviews(self):
        raw = _make_png_bytes()
        _, fw_res = self.fw.inspect_and_enforce(
            raw, filename="reconcile.png", infer_fn=lambda im: ("apple | knife | smoke", "")
        )
        h1 = self.fw.get_health()
        self.assertEqual(h1.total_requests, 1)
        self.assertEqual(h1.held_requests, 1)

        self.fw.review_held_tag(fw_res.event_id, "knife", approve=False, reviewer="alice")
        h2 = self.fw.get_health()
        self.assertEqual(h2.total_requests, 1)  # Never incremented by review
        # Rejecting even one held tag immediately blocks the entire image
        self.assertEqual(h2.held_requests, 0)
        self.assertEqual(h2.blocked_requests, 1)

        # Approving another tag on an already-BLOCKED image cannot un-block it
        self.fw.review_held_tag(fw_res.event_id, "smoke", approve=True, reviewer="bob")
        h3 = self.fw.get_health()
        self.assertEqual(h3.total_requests, 1)
        self.assertEqual(h3.held_requests, 0)
        self.assertEqual(h3.blocked_requests, 1)
        self.assertEqual(
            h3.total_requests,
            h3.allowed_requests
            + h3.held_requests
            + h3.blocked_requests
            + h3.error_requests,
        )

    # ── Reset System & Batch Image Preview Tests ────────────────────────────

    # 38. Reset history clears batches, events, and review images but preserves policies
    def test_38_reset_history_preserves_policies(self):
        self.fw.add_or_update_rule("custom_tag", RuleDecision.BLOCK, "Custom rule")
        zbytes = _make_zip_bytes({"a.png": _make_png_bytes()})
        self.fw.run_zip_batch(zbytes, "hist.zip", infer_fn=lambda im: ("cat", ""))
        self.assertEqual(len(self.fw.get_batches()), 1)
        self.assertEqual(len(self.fw.get_events()), 1)
        self.assertGreater(len(list(self.fw.storage.review_images_dir.iterdir())), 0)

        self.fw.reset_test_history()
        self.assertEqual(self.fw.get_batches(), [])
        self.assertEqual(self.fw.get_events(), [])
        self.assertEqual(list(self.fw.storage.review_images_dir.iterdir()), [])
        self.assertEqual(self.fw.get_health().total_requests, 0)
        # Custom policy rule must still be present
        self.assertIn("custom_tag", self.fw.get_active_profile().rules)

    # 39. Full reset clears history AND restores default policies
    def test_39_reset_all_restores_default_policies(self):
        self.fw.add_or_update_rule("custom_tag", RuleDecision.BLOCK, "Custom rule")
        self.fw.inspect_and_enforce(_make_png_bytes(), "x.png", infer_fn=lambda im: ("cat", ""))
        self.fw.reset_all_data()
        self.assertEqual(self.fw.get_events(), [])
        self.assertEqual(self.fw.get_health().total_requests, 0)
        self.assertNotIn("custom_tag", self.fw.get_active_profile().rules)

    # 40. Batch rows retrieve their own distinct original-resolution images
    def test_40_batch_rows_retrieve_distinct_original_images(self):
        img1 = _make_png_bytes(90, 60, fmt="PNG", color=(255, 0, 0))
        img2 = _make_png_bytes(140, 100, fmt="JPEG", color=(0, 255, 0))
        zbytes = _make_zip_bytes({"red.png": img1, "green.jpg": img2})
        summary, _ = self.fw.run_zip_batch(zbytes, "two.zip", infer_fn=lambda im: ("knife", ""))
        batch_events = self.fw.get_batch_events(summary.batch_id)
        self.assertEqual(len(batch_events), 2)

        by_name = {e.filename: e for e in batch_events}
        self.assertNotEqual(by_name["red.png"].image_ref, by_name["green.jpg"].image_ref)
        loaded_red = self.fw.storage.load_review_image(by_name["red.png"].image_ref)
        loaded_green = self.fw.storage.load_review_image(by_name["green.jpg"].image_ref)
        self.assertEqual(loaded_red.size, (90, 60))
        self.assertEqual(loaded_green.size, (140, 100))

    # 41. Exact JPEG bytes preserved + 3 separate image rejections all recorded
    def test_41_raw_jpeg_bytes_preserved_and_multi_image_rejections(self):
        jpg1 = _make_png_bytes(100, 80, fmt="JPEG", color=(10, 20, 30))
        jpg2 = _make_png_bytes(110, 90, fmt="JPEG", color=(40, 50, 60))
        jpg3 = _make_png_bytes(120, 100, fmt="JPEG", color=(70, 80, 90))
        zbytes = _make_zip_bytes({"p1.jpg": jpg1, "p2.jpg": jpg2, "p3.jpg": jpg3})
        summary, _ = self.fw.run_zip_batch(
            zbytes, "three_jpgs.zip", infer_fn=lambda im: ("apple | knife", "")
        )
        batch_events = self.fw.get_batch_events(summary.batch_id)
        by_name = {e.filename: e for e in batch_events}
        self.assertEqual(self.fw.storage.load_review_image_bytes(by_name["p1.jpg"].image_ref), jpg1)
        self.assertEqual(self.fw.storage.load_review_image_bytes(by_name["p2.jpg"].image_ref), jpg2)
        self.assertEqual(self.fw.storage.load_review_image_bytes(by_name["p3.jpg"].image_ref), jpg3)

        for fname in ("p1.jpg", "p2.jpg", "p3.jpg"):
            updated = self.fw.review_held_tag(
                by_name[fname].event_id, "knife", approve=False, reason=f"Rejected {fname}", reviewer="op"
            )
            self.assertIsNotNone(updated)
            self.assertEqual(updated.final_outcome, FinalOutcome.BLOCKED.value)
            self.assertEqual(updated.released_tags, [])
            self.assertIn("knife", updated.blocked_tags)

        all_events = self.fw.get_events()
        review_events = [e for e in all_events if e.event_type == "HUMAN_REVIEW"]
        self.assertEqual(len(review_events), 3)
        health = self.fw.get_health()
        self.assertEqual(health.total_requests, 3)
        self.assertEqual(health.blocked_requests, 3)
        self.assertEqual(health.held_requests, 0)


if __name__ == "__main__":
    unittest.main()
