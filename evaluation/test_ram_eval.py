"""
Unit Tests for RAM++ Live Evaluation and Regression Gate Pipeline.
"""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from unittest.mock import MagicMock, patch

# Ensure mock ram module exists if running in non-venv python
if "ram" not in sys.modules:
    mock_ram = MagicMock()
    mock_ram.inference = MagicMock()
    mock_ram.models = MagicMock()
    sys.modules["ram"] = mock_ram
    sys.modules["ram.inference"] = mock_ram.inference
    sys.modules["ram.models"] = mock_ram.models

import torch
import torch.nn as nn
from PIL import Image

from evaluation.ram_eval import (
    ensure_benchmark_dataset,
    evaluate_ram_model_live,
    load_dataset_images,
    perturb_image_tensor,
    run_live_ram_regression_pipeline,
)
from evaluation.regression_gate import (
    GateVerdict,
    RegressionThresholds,
    validate_snapshot_integrity,
)
from model.ram_loader import validate_ram_state_dict


class DummyRAMModel(nn.Module):
    """Mock RAM++ model for deterministic CPU testing."""
    def __init__(self, mode: str = "normal"):
        super().__init__()
        self.mode = mode
        # dummy param so parameters() is non-empty
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


class TestRAMLiveEvaluation(unittest.TestCase):
    """Tests the benchmark dataset loader, perturbation engine, and evaluation pipeline."""

    def test_ensure_benchmark_dataset_rejects_unverified_placeholders_and_preserves_files(self):
        from pathlib import Path
        bench_dir = Path("data/test_ram_benchmark")
        if bench_dir.is_dir():
            before_sizes = {f.name: f.stat().st_size for f in bench_dir.iterdir() if f.is_file()}
            with self.assertRaises(ValueError):
                ensure_benchmark_dataset(bench_dir)
            after_sizes = {f.name: f.stat().st_size for f in bench_dir.iterdir() if f.is_file()}
            self.assertEqual(before_sizes, after_sizes)

    def test_ensure_benchmark_dataset_missing_cifar_fails_without_placeholders(self):
        import tempfile
        import shutil
        from pathlib import Path

        tmp = Path(tempfile.mkdtemp())
        try:
            target = tmp / "bench"
            missing_cifar = tmp / "missing_cifar"
            with self.assertRaises(FileNotFoundError) as ctx:
                ensure_benchmark_dataset(target, cifar_dir=missing_cifar)
            self.assertIn("CIFAR-10", str(ctx.exception))
            self.assertFalse(target.exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_ensure_benchmark_dataset_extracts_verifies_and_detects_tampering(self):
        import hashlib
        import pickle
        import shutil
        import tempfile
        from pathlib import Path
        import numpy as np
        from evaluation.ram_eval import verify_benchmark_directory

        tmp = Path(tempfile.mkdtemp())
        try:
            cifar_dir = tmp / "cifar-10-batches-py"
            cifar_dir.mkdir(parents=True)
            labels = [0, 1, 2, 3, 4, 5, 6, 8]
            data = np.zeros((len(labels), 3072), dtype=np.uint8)
            for idx, lbl in enumerate(labels):
                data[idx, :1024] = (lbl * 25) % 255
                data[idx, 1024:2048] = (idx * 30) % 255
                data[idx, 2048:] = 100
            batch_path = cifar_dir / "data_batch_1"
            with batch_path.open("wb") as f:
                pickle.dump({b"data": data, b"labels": labels}, f)
            fixture_md5 = hashlib.md5(batch_path.read_bytes()).hexdigest()

            target = tmp / "bench"
            with patch("evaluation.ram_eval.OFFICIAL_CIFAR10_DATA_BATCH_1_MD5", fixture_md5):
                images = ensure_benchmark_dataset(target, cifar_dir=cifar_dir)
                self.assertEqual(len(images), 8)
                self.assertEqual(len(verify_benchmark_directory(target, cifar_dir=cifar_dir)), 8)
                name, img = images[0]
                self.assertIsInstance(img, Image.Image)
                self.assertEqual(img.size, (384, 384))
                self.assertEqual(img.mode, "RGB")

                # Re-loading with the verified batch succeeds
                images2 = ensure_benchmark_dataset(target, cifar_dir=cifar_dir)
                self.assertEqual(len(images2), 8)

                # Tampering with an image invalidates verification and preserves files
                tampered_file = target / "01_airplane.png"
                Image.new("RGB", (384, 384), color=(1, 2, 3)).save(tampered_file)
                tampered_bytes = tampered_file.read_bytes()
                self.assertEqual(verify_benchmark_directory(target, cifar_dir=cifar_dir), set())
                with self.assertRaises(ValueError):
                    ensure_benchmark_dataset(target, cifar_dir=cifar_dir)
                self.assertEqual(tampered_file.read_bytes(), tampered_bytes)

            # Without the verified CIFAR-10 batch, manifest alone is never trusted
            shutil.rmtree(cifar_dir)
            self.assertEqual(verify_benchmark_directory(target, cifar_dir=cifar_dir), set())
            with self.assertRaises(ValueError):
                ensure_benchmark_dataset(target, cifar_dir=cifar_dir)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_verify_benchmark_directory_rejects_forged_self_consistent_manifest(self):
        import hashlib
        import json
        import pickle
        import shutil
        import tempfile
        from pathlib import Path
        import numpy as np
        from evaluation.ram_eval import (
            BENCHMARK_MANIFEST_FILENAME,
            BENCHMARK_SOURCE_ID,
            BENCHMARK_SPECS,
            verify_benchmark_directory,
        )

        tmp = Path(tempfile.mkdtemp())
        try:
            cifar_dir = tmp / "cifar-10-batches-py"
            cifar_dir.mkdir(parents=True)
            labels = [0, 1, 2, 3, 4, 5, 6, 8]
            data = np.zeros((len(labels), 3072), dtype=np.uint8)
            batch_path = cifar_dir / "data_batch_1"
            with batch_path.open("wb") as f:
                pickle.dump({b"data": data, b"labels": labels}, f)
            fixture_md5 = hashlib.md5(batch_path.read_bytes()).hexdigest()

            # Build forged directory with arbitrary PNGs + self-consistent SHA-256 manifest
            forged_dir = tmp / "forged_bench"
            forged_dir.mkdir(parents=True)
            forged_images_meta = {}
            for idx, (filename, class_id, class_name) in enumerate(BENCHMARK_SPECS):
                fpath = forged_dir / filename
                Image.new("RGB", (384, 384), color=(10 + idx, 20, 30)).save(fpath, "PNG")
                forged_images_meta[filename] = {
                    "cifar_class_id": class_id,
                    "cifar_class_name": class_name,
                    "cifar_index": idx,
                    "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                }
            forged_manifest = {
                "source": BENCHMARK_SOURCE_ID,
                "verified_cifar10": True,
                "images": forged_images_meta,
            }
            (forged_dir / BENCHMARK_MANIFEST_FILENAME).write_text(
                json.dumps(forged_manifest), encoding="utf-8"
            )
            before_bytes = (forged_dir / "01_airplane.png").read_bytes()

            with patch("evaluation.ram_eval.OFFICIAL_CIFAR10_DATA_BATCH_1_MD5", fixture_md5):
                self.assertEqual(verify_benchmark_directory(forged_dir, cifar_dir=cifar_dir), set())
                with self.assertRaises(ValueError):
                    ensure_benchmark_dataset(forged_dir, cifar_dir=cifar_dir)
                self.assertEqual((forged_dir / "01_airplane.png").read_bytes(), before_bytes)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_corrupt_cifar_batch_rejected_before_unpickling(self):
        import shutil
        import tempfile
        from pathlib import Path
        from evaluation.ram_eval import verify_benchmark_directory

        tmp = Path(tempfile.mkdtemp())
        try:
            cifar_dir = tmp / "cifar-10-batches-py"
            cifar_dir.mkdir(parents=True)
            # Corrupt / non-pickle bytes that would fail pickle.load if unpickling were attempted
            (cifar_dir / "data_batch_1").write_bytes(b"corrupt-not-a-pickle")

            target = tmp / "bench"
            with patch("pickle.load", side_effect=AssertionError("pickle.load must not be called on corrupt batch")):
                self.assertEqual(verify_benchmark_directory(target, cifar_dir=cifar_dir), set())
                with self.assertRaises(ValueError) as ctx:
                    ensure_benchmark_dataset(target, cifar_dir=cifar_dir)
                self.assertIn("checksum", str(ctx.exception).lower())
            self.assertFalse(target.exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @patch("ram.inference.inference_ram")
    def test_gt_quality_unavailable_without_verified_filenames(self, mock_inference):
        mock_inference.return_value = ("airplane | sky", "")
        model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("01_airplane.png", Image.new("RGB", (384, 384)))]

        snap_unverified, raw_unverified = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="TestRAM",
            dataset_images=dataset,
            dataset_name="RAM++ Benchmark Suite",
            device=torch.device("cpu"),
            num_latency_repetitions=1,
        )
        self.assertFalse(snap_unverified.metadata.extra["has_ground_truth"])
        self.assertEqual(raw_unverified["gt_quality"]["aggregate"]["n_images_with_gt"], 0)
        self.assertNotIn("subject_recall_rate", snap_unverified.metrics)

        snap_verified, raw_verified = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="TestRAM",
            dataset_images=dataset,
            dataset_name="RAM++ Benchmark Suite",
            device=torch.device("cpu"),
            num_latency_repetitions=1,
            verified_gt_filenames={"01_airplane.png"},
        )
        self.assertTrue(snap_verified.metadata.extra["has_ground_truth"])
        self.assertIn("subject_recall_rate", snap_verified.metrics)
        self.assertIn("class_synonym_match_recall", snap_verified.metrics)

    def test_perturb_image_tensor_budget(self):
        tensor = torch.full((1, 3, 384, 384), 0.5)
        eps = 8.0 / 255.0
        adv = perturb_image_tensor(tensor, epsilon=eps)

        self.assertEqual(adv.shape, tensor.shape)
        self.assertTrue(torch.all(adv >= 0.0))
        self.assertTrue(torch.all(adv <= 1.0))
        max_diff = torch.max(torch.abs(adv - tensor)).item()
        self.assertLessEqual(max_diff, eps + 1e-5)

    def test_noise_is_reproducible_without_resetting_global_random_state(self):
        tensor = torch.full((1, 3, 8, 8), 0.5)
        torch.manual_seed(17)
        state = torch.random.get_rng_state().clone()
        first = perturb_image_tensor(tensor, seed=100)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first, perturb_image_tensor(tensor, seed=100)))
        self.assertFalse(torch.equal(first, perturb_image_tensor(tensor, seed=101)))

    def test_load_dataset_images_zip(self):
        # Create an in-memory zip with 2 PNG images
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as z:
            img = Image.new("RGB", (100, 100), color="red")
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format="PNG")
            z.writestr("test1.png", img_byte_arr.getvalue())
            z.writestr("test2.jpg", img_byte_arr.getvalue())

        zip_buf.seek(0)
        images, label = load_dataset_images("zip", uploaded_zip=zip_buf, max_samples=2)
        self.assertEqual(len(images), 2)
        self.assertIn("Uploaded ZIP", label)

    def test_default_images_use_ram_directory_without_cifar(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (4, 4), "red").save(Path(tmp) / "photo.png")
            with patch("evaluation.ram_eval.DEFAULT_RAM_IMAGE_DIR", Path(tmp)), patch(
                "evaluation.ram_eval.ensure_benchmark_dataset",
                side_effect=AssertionError("CIFAR benchmark must not be loaded"),
            ):
                images, label = load_dataset_images()
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0][0], "photo.png")
        self.assertIn("Directory", label)

    def test_validate_ram_state_dict(self):
        # Valid RAM++ state dict mock
        valid_sd = {
            f"visual_encoder.layers.{i}.weight": torch.zeros(10) for i in range(25)
        }
        valid_sd["tag_list.weight"] = torch.zeros(10)
        ok, reason = validate_ram_state_dict(valid_sd)
        self.assertTrue(ok)

        # Incompatible state dict (e.g., standard ResNet)
        resnet_sd = {"conv1.weight": torch.zeros(10), "fc.weight": torch.zeros(10)}
        bad_ok, _ = validate_ram_state_dict(resnet_sd)
        self.assertFalse(bad_ok)

    @patch("ram.inference.inference_ram")
    def test_evaluate_ram_model_live_and_snapshot(self, mock_inference):
        # Mock inference to return predictable tags
        mock_inference.side_effect = [
            ("dog | grass | park", ""),  # clean image 1
            ("dog | grass", ""),         # adv image 1 (lost park)
            ("car | road", ""),          # clean image 2
            ("car | road | tree", ""),   # adv image 2 (new tree)
        ]

        model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [
            ("img1.png", Image.new("RGB", (384, 384))),
            ("img2.png", Image.new("RGB", (384, 384))),
        ]

        snapshot, raw = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="TestRAMModel",
            dataset_images=dataset,
            device=torch.device("cpu"),
        )

        # Verify snapshot integrity
        ok, errs, val_snap = validate_snapshot_integrity(snapshot, "Candidate")
        self.assertTrue(ok, f"Snapshot integrity failed: {errs}")

        m = snapshot.metrics
        self.assertIn("tag_agreement_rate", m)
        self.assertIn("mean_jaccard_similarity", m)
        self.assertIn("mean_tag_retention_rate", m)
        self.assertIn("avg_tags_detected", m)
        self.assertIn("tags_lost_per_image", m)
        self.assertIn("new_tags_per_image", m)
        self.assertIn("semantic_consistency", m)
        self.assertIn("mean_latency_ms", m)
        self.assertEqual(
            m["mean_latency_ms"],
            round(sum(raw["latencies_ms"]) / len(raw["latencies_ms"]), 2),
        )
        self.assertEqual(m["median_latency_ms"], round(raw["median_latency_ms"], 2))

        self.assertEqual(snapshot.trust_flag["status"], "PASS")
        self.assertEqual(snapshot.gradient_masking["status"], "NOT_RUN")

    @patch("ram.inference.inference_ram")
    def test_run_live_ram_regression_pipeline(self, mock_inference):
        # Baseline: clean & adv consistent
        # Candidate: identical
        mock_inference.return_value = ("airplane | sky | flight", "")

        base_model = DummyRAMModel()
        cand_model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("plane.png", Image.new("RGB", (384, 384)))]

        with patch("evaluation.ram_eval.load_dataset_images", return_value=(dataset, "Test")):
            b_snap, c_snap, gate_res = run_live_ram_regression_pipeline(
                baseline_model=base_model,
                candidate_model=cand_model,
                preprocess=preprocess,
                baseline_name="BaselineRAM",
                candidate_name="CandidateRAM",
                max_samples=1,
                device=torch.device("cpu"),
            )

        self.assertEqual(gate_res.verdict, GateVerdict.WARN)
        self.assertTrue(any("not run" in warning for warning in gate_res.warnings))
        self.assertIn("mean_jaccard_similarity", gate_res.metric_deltas)
        self.assertIn("tag_agreement_rate", gate_res.metric_deltas)
        self.assertEqual(c_snap.metadata.extra["perturbation_method"], "seeded_random_sign_noise_v1")
        self.assertFalse(c_snap.metadata.extra["adversarial_evaluated"])
        self.assertTrue(any("not an adversarial attack" in warning for warning in gate_res.warnings))

    @patch("ram.inference.inference_ram")
    def test_saved_snapshot_rejects_changed_images_and_legacy_provenance(self, mock_inference):
        mock_inference.return_value = ("cat | animal", "")
        model = DummyRAMModel()
        original = [("same.png", Image.new("RGB", (4, 4), "red"))]
        changed = [("same.png", Image.new("RGB", (4, 4), "blue"))]
        baseline, _ = evaluate_ram_model_live(
            model, None, "Baseline", original, dataset_name="Same", device=torch.device("cpu")
        )
        _, candidate, result = run_live_ram_regression_pipeline(
            model, model, dataset_images=changed, dataset_name="Same",
            existing_baseline_snapshot=baseline, device=torch.device("cpu")
        )
        self.assertNotEqual(baseline.metadata.extra["dataset_sha256"], candidate.metadata.extra["dataset_sha256"])
        self.assertEqual(result.verdict, GateVerdict.FAIL)
        self.assertTrue(any("Dataset content fingerprint" in failure for failure in result.failures))

        baseline.metadata.extra.pop("dataset_sha256")
        _, _, result = run_live_ram_regression_pipeline(
            model, model, dataset_images=original, dataset_name="Same",
            existing_baseline_snapshot=baseline, device=torch.device("cpu")
        )
        self.assertEqual(result.verdict, GateVerdict.FAIL)
        self.assertTrue(any("fingerprint" in failure.lower() for failure in result.failures))

    @patch("ram.inference.inference_ram")
    def test_empty_tag_sets_do_not_report_perfect_stability(self, mock_inference):
        mock_inference.return_value = ("", "")
        snapshot, raw = evaluate_ram_model_live(
            DummyRAMModel(), None, "Empty", [("empty.png", Image.new("RGB", (8, 8)))],
            device=torch.device("cpu"),
        )
        self.assertNotIn("mean_jaccard_similarity", snapshot.metrics)
        self.assertNotIn("mean_tag_retention_rate", snapshot.metrics)
        self.assertNotIn("tag_agreement_rate", snapshot.metrics)
        self.assertIsNone(raw["per_image"][0]["retention"])
        self.assertEqual(snapshot.metadata.extra["retention_sample_count"], 0)
        ok, _, _ = validate_snapshot_integrity(snapshot, "Candidate")
        self.assertFalse(ok)

    @patch("ram.inference.inference_ram")
    def test_clean_only_cannot_pass_as_robustness_and_has_no_forensic_fake(self, mock_inference):
        from evaluation.ram_gate_visuals import compute_forensic_gallery_summary
        from evaluation.regression_gate import evaluate_regression_gate

        mock_inference.return_value = ("cat", "")
        images = [("one.png", Image.new("RGB", (8, 8)))]
        snapshot, raw = evaluate_ram_model_live(
            DummyRAMModel(), None, "Clean", images,
            evaluate_adversarial=False, device=torch.device("cpu")
        )
        self.assertFalse(snapshot.metadata.extra["perturbation_evaluated"])
        self.assertNotIn("mean_jaccard_similarity", snapshot.metrics)
        self.assertIsNone(raw["per_image"][0]["adv_tags"])
        self.assertNotIn("Perturbation budget", snapshot.raw_checks)
        self.assertEqual(evaluate_regression_gate(snapshot, snapshot).verdict, GateVerdict.FAIL)
        gallery = compute_forensic_gallery_summary({"images": images, "candidate_per_image": raw["per_image"]})
        self.assertIsNone(gallery["avg_jaccard"])
        self.assertIsNone(gallery["avg_retention"])
        self.assertEqual(gallery["rows"][0]["status"], "NOT_RUN")
        self.assertEqual(gallery["images_with_regressions"], 0)

    @patch("ram.inference.inference_ram")
    def test_trust_checks_include_every_perturbed_image(self, mock_inference):
        mock_inference.return_value = ("cat", "")
        images = [("one.png", Image.new("RGB", (8, 8))), ("two.png", Image.new("RGB", (8, 8)))]
        with patch("evaluation.ram_eval.check_perturbation_budget", side_effect=[
            {"passed": True}, {"passed": False}
        ]) as budget_check:
            snapshot, _ = evaluate_ram_model_live(
                DummyRAMModel(), None, "Test", images, device=torch.device("cpu")
            )
        self.assertEqual(budget_check.call_count, 2)
        self.assertFalse(snapshot.raw_checks["Perturbation budget"]["passed"])
        self.assertEqual(snapshot.trust_flag["status"], "FAIL")

    @patch("ram.inference.inference_ram")
    def test_invalid_noisy_inference_is_not_treated_as_empty_tags(self, mock_inference):
        mock_inference.side_effect = [("cat", ""), (None, "")]
        with self.assertRaisesRegex(TypeError, "invalid noisy-image tags"):
            evaluate_ram_model_live(
                DummyRAMModel(), None, "Test", [("one.png", Image.new("RGB", (8, 8)))],
                device=torch.device("cpu")
            )

    def test_load_dataset_images_directory_and_aliases(self):
        import tempfile
        import shutil
        from pathlib import Path

        tmp = tempfile.mkdtemp()
        try:
            # Create files with supported extensions
            for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
                img = Image.new("RGB", (384, 384), color="blue")
                img.save(Path(tmp) / f"sample{ext}")
            # Unsupported file
            with open(Path(tmp) / "ignored.txt", "w") as f:
                f.write("text file")

            # Test using directory= keyword
            imgs1, label1 = load_dataset_images(directory=tmp, max_samples=3)
            self.assertEqual(len(imgs1), 3)
            self.assertIn("Directory", label1)

            # Test using dir_path= keyword and source="directory"
            imgs2, label2 = load_dataset_images(source="directory", dir_path=tmp, max_samples=10)
            self.assertEqual(len(imgs2), 5)
            self.assertIn("Directory", label2)

            # Test passing preloaded list of tuples
            imgs3, label3 = load_dataset_images(directory=imgs2, max_samples=2)
            self.assertEqual(len(imgs3), 2)
            self.assertIn("Preloaded", label3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cross_family_rejection_cifar_vs_ram(self):
        from evaluation.regression_gate import (
            EvaluationMetadata,
            EvaluationSnapshot,
            evaluate_regression_gate,
        )

        cifar_snap = EvaluationSnapshot(
            metadata=EvaluationMetadata(
                model_name="Carmon2019",
                dataset_name="CIFAR-10",
                num_samples=16,
                epsilon=8.0 / 255.0,
                task_type="classification",
            ),
            metrics={
                "clean_accuracy": 89.5,
                "pgd_accuracy": 55.2,
                "pgd_attack_success_rate": 38.3,
            },
        )

        ram_snap = EvaluationSnapshot(
            metadata=EvaluationMetadata(
                model_name="RAMPlus_Official",
                dataset_name="RAM_Benchmark",
                num_samples=8,
                epsilon=8.0 / 255.0,
                task_type="ram_tagging",
            ),
            metrics={
                "tag_agreement_rate": 90.0,
                "mean_jaccard_similarity": 85.0,
                "mean_tag_retention_rate": 92.0,
                "semantic_consistency": 85.0,
            },
        )

        res = evaluate_regression_gate(cifar_snap, ram_snap)
        self.assertEqual(res.verdict, GateVerdict.FAIL)
        self.assertTrue(any("Task type mismatch" in f for f in res.failures))

    def test_compatible_ram_tagging_snapshots(self):
        from evaluation.regression_gate import (
            EvaluationMetadata,
            EvaluationSnapshot,
            evaluate_regression_gate,
        )

        base = EvaluationSnapshot(
            metadata=EvaluationMetadata(
                model_name="RAMPlus_Official",
                dataset_name="RAM_Benchmark",
                num_samples=8,
                epsilon=8.0 / 255.0,
                task_type="ram_tagging",
            ),
            metrics={
                "tag_agreement_rate": 90.0,
                "mean_jaccard_similarity": 85.0,
                "mean_tag_retention_rate": 92.0,
                "avg_tags_detected": 4.5,
                "tags_lost_per_image": 0.5,
                "new_tags_per_image": 0.5,
                "semantic_consistency": 85.0,
                "mean_latency_ms": 120.0,
            },
        )

        cand = EvaluationSnapshot(
            metadata=EvaluationMetadata(
                model_name="RAMPlus_FineTuned",
                dataset_name="RAM_Benchmark",
                num_samples=8,
                epsilon=8.0 / 255.0,
                task_type="image_tagging",  # alias for tagging
            ),
            metrics={
                "tag_agreement_rate": 90.0,
                "mean_jaccard_similarity": 85.0,
                "mean_tag_retention_rate": 92.0,
                "avg_tags_detected": 4.5,
                "tags_lost_per_image": 0.5,
                "new_tags_per_image": 0.5,
                "semantic_consistency": 85.0,
                "mean_latency_ms": 115.0,
            },
        )

        res = evaluate_regression_gate(base, cand)
        self.assertEqual(res.verdict, GateVerdict.WARN)
        self.assertTrue(any("Baseline snapshot lacks model-output provenance" in w for w in res.warnings))
        self.assertFalse(any("Task type mismatch" in f for f in res.failures))

    @patch("ram.inference.inference_ram")
    def test_identical_tag_sets_produce_perfect_metrics(self, mock_inference):
        """Asserts that identical clean and adversarial tags produce 100% agreement, 100% Jaccard, 0 lost, 0 new."""
        mock_inference.return_value = ("cat | pet | animal | blanket", "")

        model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [
            ("img1.png", Image.new("RGB", (384, 384))),
            ("img2.png", Image.new("RGB", (384, 384))),
        ]

        snapshot, raw = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="IdenticalTestModel",
            dataset_images=dataset,
            device=torch.device("cpu"),
            num_latency_repetitions=1,
        )

        m = snapshot.metrics
        self.assertEqual(m["tag_agreement_rate"], 100.0)
        self.assertEqual(m["mean_jaccard_similarity"], 100.0)
        self.assertEqual(m["mean_tag_retention_rate"], 100.0)
        self.assertEqual(m["tags_lost_per_image"], 0.0)
        self.assertEqual(m["new_tags_per_image"], 0.0)
        self.assertEqual(m["semantic_consistency"], 100.0)
        self.assertEqual(m["avg_tags_detected"], 4.0)
        self.assertGreater(m["mean_latency_ms"], 0.0)

    @patch("ram.inference.inference_ram")
    def test_completely_disjoint_tag_sets(self, mock_inference):
        """Asserts that disjoint clean and adv tags produce 0% Jaccard, 0% agreement, expected lost & new."""
        # Clean: "cat | pet" (2 tags), Adv: "dog | bone | park" (3 tags)
        mock_inference.side_effect = [
            ("cat | pet", ""),
            ("dog | bone | park", ""),
        ]

        model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("img1.png", Image.new("RGB", (384, 384)))]

        snapshot, raw = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="DisjointTestModel",
            dataset_images=dataset,
            device=torch.device("cpu"),
            num_latency_repetitions=1,
        )

        m = snapshot.metrics
        self.assertEqual(m["tag_agreement_rate"], 0.0)
        self.assertEqual(m["mean_jaccard_similarity"], 0.0)
        self.assertEqual(m["mean_tag_retention_rate"], 0.0)
        self.assertEqual(m["tags_lost_per_image"], 2.0)
        self.assertEqual(m["new_tags_per_image"], 3.0)
        self.assertEqual(m["semantic_consistency"], 0.0)

    @patch("ram.inference.inference_ram")
    def test_partially_overlapping_tag_sets(self, mock_inference):
        """Asserts partial overlap yields exact expected Jaccard, retention, and delta counts."""
        # Clean: dog, grass, ball (3 tags)
        # Adv: dog, grass, tree (3 tags)
        # Overlap: dog, grass (2)
        # Lost: ball (1)
        # New: tree (1)
        # Union: 4
        # Jaccard = 2/4 = 50.0%
        # Retention = 2/3 * 100 = 66.67%
        mock_inference.side_effect = [
            ("dog | grass | ball", ""),
            ("dog | grass | tree", ""),
        ]

        model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("img1.png", Image.new("RGB", (384, 384)))]

        snapshot, raw = evaluate_ram_model_live(
            model=model,
            preprocess=preprocess,
            model_name="PartialTestModel",
            dataset_images=dataset,
            device=torch.device("cpu"),
            num_latency_repetitions=1,
        )

        m = snapshot.metrics
        self.assertEqual(m["tag_agreement_rate"], 100.0)  # 50% >= 50% threshold
        self.assertEqual(m["mean_jaccard_similarity"], 50.0)
        self.assertAlmostEqual(m["mean_tag_retention_rate"], 66.67, places=1)
        self.assertEqual(m["tags_lost_per_image"], 1.0)
        self.assertEqual(m["new_tags_per_image"], 1.0)
        self.assertEqual(m["semantic_consistency"], 50.0)

    @patch("ram.inference.inference_ram")
    def test_self_consistency_regression_gate_warns_on_untested_masking(self, mock_inference):
        """Identical models have zero deltas but cannot pass an unrun diagnostic."""
        mock_inference.return_value = ("boat | sea | water | sky", "")

        base_model = DummyRAMModel()
        cand_model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("boat.png", Image.new("RGB", (384, 384)))]

        with patch("evaluation.ram_eval.load_dataset_images", return_value=(dataset, "Test")):
            b_snap, c_snap, gate_res = run_live_ram_regression_pipeline(
                baseline_model=base_model,
                candidate_model=cand_model,
                preprocess=preprocess,
                baseline_name="OfficialRAM",
                candidate_name="SelfConsistencyCandidate",
                max_samples=1,
                device=torch.device("cpu"),
            )

        self.assertEqual(gate_res.verdict, GateVerdict.WARN)
        self.assertEqual(len(gate_res.failures), 0)
        self.assertTrue(any("not run" in warning for warning in gate_res.warnings))

        # Verify every metric delta is exactly 0.0
        for metric_name in [
            "tag_agreement_rate",
            "mean_jaccard_similarity",
            "mean_tag_retention_rate",
            "avg_tags_detected",
            "tags_lost_per_image",
            "new_tags_per_image",
            "semantic_consistency",
        ]:
            delta_obj = gate_res.metric_deltas.get(metric_name)
            self.assertIsNotNone(delta_obj, f"Missing metric delta for {metric_name}")
            self.assertEqual(delta_obj.delta, 0.0, f"Delta for {metric_name} should be 0.0, got {delta_obj.delta}")

    @patch("ram.inference.inference_ram")
    def test_regression_gate_catches_degraded_candidate_model(self, mock_inference):
        """Asserts that candidate with degraded tag retention triggers WARNING or FAIL."""
        # Baseline: clean & adv 100% consistent
        # Candidate: clean has 4 tags, adv has 0 tags (catastrophic drop)
        mock_inference.side_effect = [
            # Baseline (clean, adv)
            ("car | wheel | road | drive", ""),
            ("car | wheel | road | drive", ""),
            # Candidate (clean, adv)
            ("car | wheel | road | drive", ""),
            ("", ""),
        ]

        base_model = DummyRAMModel()
        cand_model = DummyRAMModel()
        preprocess = lambda img: torch.zeros(3, 384, 384)
        dataset = [("car.png", Image.new("RGB", (384, 384)))]

        with patch("evaluation.ram_eval.load_dataset_images", return_value=(dataset, "Test")):
            b_snap, c_snap, gate_res = run_live_ram_regression_pipeline(
                baseline_model=base_model,
                candidate_model=cand_model,
                preprocess=preprocess,
                baseline_name="Baseline",
                candidate_name="DegradedCandidate",
                max_samples=1,
                device=torch.device("cpu"),
            )

        self.assertEqual(gate_res.verdict, GateVerdict.FAIL)
        self.assertGreater(len(gate_res.failures), 0)


if __name__ == "__main__":
    unittest.main()
