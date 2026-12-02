import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from evaluation.atlas_mapping import AtlasMappingError
from evaluation.ci_gate import (
    GateConfigurationError,
    _dataset_images_and_hash,
    _make_evidence,
    load_gate_config,
    main,
    run_ci_gate,
)
from evaluation.regression_gate import (
    EvaluationMetadata,
    EvaluationSnapshot,
    GateVerdict,
    RegressionThresholds,
    evaluate_regression_gate,
)

ATLAS_FIXTURES = Path(__file__).parent / "fixtures" / "atlas"


def _snapshot(dataset_sha, retention=90.0, jaccard=80.0, tags_lost=1.0):
    return EvaluationSnapshot(
        metadata=EvaluationMetadata(
            model_name="fixture",
            dataset_name="RAM++ CI Benchmark",
            num_samples=1,
            epsilon=0.0156862745,
            alpha=0.0039215686,
            pgd_steps=10,
            random_start=False,
            task_type="ram_tagging",
            evaluation_protocol="ram_adversarial_384_v1",
            extra={
                "dataset_sha256": dataset_sha,
                "perturbation_method": "fgsm_pgd_tag_suppression",
                "perturbation_seed_rule": "deterministic_start_at_clean_image",
                "perturbation_evaluated": True,
                "model_output_mode": "unmodified_model_output",
            },
        ),
        metrics={
            "tag_retention_rate": retention,
            "mean_tag_retention_rate": retention,
            "mean_jaccard_similarity": jaccard,
            "tags_lost_per_image": tags_lost,
            "new_tags_per_image": 0.0,
            "semantic_consistency": jaccard,
            "avg_tags_detected": 5.0,
            "mean_latency_ms": 10.0,
        },
        trust_flag={"status": "PASS", "passed": 3, "failed": 0, "total": 3},
        gradient_masking={"status": "NO_STRONG_SIGNAL"},
        semantic_consistency={
            "semantic_consistency": jaccard,
            "mean_jaccard_similarity": jaccard,
        },
    )


def _project(tmp_path):
    dataset = tmp_path / "benchmark"
    dataset.mkdir()
    Image.new("RGB", (16, 16), (90, 110, 130)).save(dataset / "one.png")
    _, dataset_sha = _dataset_images_and_hash(dataset, 8)
    baseline = tmp_path / "baseline.json"
    baseline_checkpoint = tmp_path / "baseline.pth"
    baseline_checkpoint.write_bytes(b"baseline-checkpoint")
    baseline_hash = hashlib.sha256(baseline_checkpoint.read_bytes()).hexdigest()
    snapshot = _snapshot(dataset_sha)
    snapshot.metadata.extra.update(
        {
            "checkpoint_name": baseline_checkpoint.name,
            "checkpoint_sha256": baseline_hash,
        }
    )
    snapshot_bytes = (json.dumps(snapshot.to_dict(), indent=2, sort_keys=True) + "\n").encode()
    baseline.write_bytes(snapshot_bytes)
    provenance = json.loads((ATLAS_FIXTURES / "provenance_valid.json").read_text())
    provenance.update(
        {
            "dataset_sha256": dataset_sha,
            "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
            "checkpoint_path": str(baseline_checkpoint.resolve()),
            "checkpoint_sha256": baseline_hash,
        }
    )
    (tmp_path / "rampp_baseline_provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    config_path = tmp_path / "gate.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "evaluation_mode": "adversarial_fgsm_pgd",
                "atlas_release": "v2026.09",
                "require_atlas_mapping": True,
                "baseline_snapshot": str(baseline),
                "candidate": {
                    "mode": "checkpoint",
                    "checkpoint_env": "TEST_GATE_CHECKPOINT",
                    "allow_official_candidate": False,
                },
                "dataset": {"source": "directory", "dir_path": str(dataset), "max_samples": 8},
                "attack": {
                    "epsilon": 0.0156862745,
                    "alpha": 0.0039215686,
                    "pgd_steps": 10,
                    "evaluate_adversarial": True,
                },
                "thresholds": {"enable_semantic_consistency": False},
                "output_dir": str(tmp_path / "out"),
            }
        ),
        encoding="utf-8",
    )
    return config_path, snapshot, dataset_sha


def test_config_defaults_equal_gate_engine_defaults(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    config_data.pop("thresholds")
    config_path.write_text(json.dumps(config_data))

    config = load_gate_config(config_path)
    assert config.thresholds == RegressionThresholds()


def test_unknown_config_key_is_rejected_with_exit_two(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    config_data["typo"] = True
    config_path.write_text(json.dumps(config_data))

    assert main(["--config", str(config_path), "--dry-run"]) == 2


def test_dry_run_writes_not_run_evidence_without_checkpoint(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config = load_gate_config(config_path)

    result = run_ci_gate(config, dry_run=True)

    assert result.exit_code == 0
    assert result.evidence["verdict"]["gate"] == "NOT_RUN"
    assert result.evidence["atlas"]["coverage"]["total_tests"] == 0
    technique = next(
        item
        for item in result.evidence["atlas"]["techniques"]
        if item["technique_id"] == "AML.T0043.000"
    )
    assert technique["status"] == "NOT_RUN"
    assert (config.output_dir / "rampp_gate_evidence.json").is_file()
    assert (config.output_dir / "rampp_gate_evidence.md").is_file()


def test_missing_baseline_returns_exit_two(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    config_data["baseline_snapshot"] = str(tmp_path / "absent.json")
    config_path.write_text(json.dumps(config_data))

    assert main(["--config", str(config_path), "--dry-run"]) == 2


def test_corrupt_or_mismatched_provenance_is_rejected(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    provenance = tmp_path / "rampp_baseline_provenance.json"
    provenance_data = json.loads((ATLAS_FIXTURES / "provenance_mismatch.json").read_text())
    baseline_path = Path(config_data["baseline_snapshot"])
    baseline_checkpoint = tmp_path / "baseline.pth"
    provenance_data.update(
        {
            "dataset_sha256": _dataset_images_and_hash(
                Path(json.loads(config_path.read_text())["dataset"]["dir_path"]), 8
            )[1],
            "snapshot_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            "checkpoint_path": str(baseline_checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(baseline_checkpoint.read_bytes()).hexdigest(),
        }
    )
    provenance.write_text(json.dumps(provenance_data), encoding="utf-8")

    assert main(["--config", str(config_path), "--dry-run"]) == 2


def test_missing_candidate_checkpoint_returns_exit_two(tmp_path, monkeypatch):
    config_path, _, _ = _project(tmp_path)
    monkeypatch.delenv("TEST_GATE_CHECKPOINT", raising=False)

    assert main(["--config", str(config_path)]) == 2


def test_full_gate_exit_codes_for_pass_warn_and_fail_candidates(tmp_path):
    config_path, baseline, dataset_sha = _project(tmp_path)
    config = load_gate_config(config_path)
    checkpoint = tmp_path / "candidate.pth"
    checkpoint.write_bytes(b"checkpoint-fixture")

    passing = run_ci_gate(
        config,
        candidate_checkpoint=checkpoint,
        candidate_snapshot=baseline,
    )
    warning = run_ci_gate(
        config,
        candidate_checkpoint=checkpoint,
        candidate_snapshot=_snapshot(dataset_sha, retention=87.0, jaccard=77.0, tags_lost=1.5),
    )
    failing = run_ci_gate(
        config,
        candidate_checkpoint=checkpoint,
        candidate_snapshot=_snapshot(dataset_sha, retention=70.0, jaccard=60.0, tags_lost=5.0),
    )

    assert passing.exit_code == 0
    assert warning.gate_result.verdict.value == "WARN"
    assert warning.exit_code == 0
    assert failing.gate_result.verdict.value == "FAIL"
    assert failing.exit_code == 1


def test_fail_on_warn_promotes_warning_to_exit_one(tmp_path):
    config_path, baseline, dataset_sha = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    config_data["fail_on_warn"] = True
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    config = load_gate_config(config_path)
    checkpoint = tmp_path / "candidate.pth"
    checkpoint.write_bytes(b"checkpoint-fixture")

    result = run_ci_gate(
        config,
        candidate_checkpoint=checkpoint,
        candidate_snapshot=_snapshot(dataset_sha, retention=87.0, jaccard=77.0, tags_lost=1.5),
    )

    assert result.gate_result.verdict.value == "WARN"
    assert result.exit_code == 1


def test_unmapped_executed_test_is_rejected(tmp_path):
    config_path, baseline, _ = _project(tmp_path)
    config = load_gate_config(config_path)
    gate = evaluate_regression_gate(baseline, baseline, config.thresholds)

    with pytest.raises(AtlasMappingError, match="Unmapped"):
        _make_evidence(
            config,
            gate,
            baseline_sha="fixture",
            baseline_snapshot=baseline,
            candidate_snapshot=baseline,
            candidate_path=None,
            candidate_sha=None,
            executed_tests=["unmapped_test"],
            test_statuses={},
            mode="EXECUTED",
            ci=False,
        )


def test_cli_import_does_not_import_streamlit():
    command = (
        "import sys; import evaluation.ci_gate; "
        "assert 'streamlit' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", command],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_official_loader_does_not_import_streamlit(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"fixture")
    (tmp_path / "upstream").mkdir()
    script = r"""
import os, sys, types
from pathlib import Path
from evaluation.ci_gate import _load_candidate_model, load_gate_config
os.environ["MODELSHIELD_RAM_PLUS_ROOT"] = str(Path(sys.argv[1]).parent)
ram = types.ModuleType("ram")
ram.__path__ = []
models = types.ModuleType("ram.models")
class DummyModel:
    def to(self, device):
        return self
    def eval(self):
        return self
models.ram_plus = lambda **kwargs: DummyModel()
sys.modules["ram"] = ram
sys.modules["ram.models"] = models
config = load_gate_config("ci/config/rampp_gate.json")
_load_candidate_model(config, Path(sys.argv[1]))
assert "streamlit" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script, str(checkpoint)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_corrupt_baseline_snapshot_is_rejected(tmp_path):
    config_path, _, _ = _project(tmp_path)
    config_data = json.loads(config_path.read_text())
    baseline_path = Path(config_data["baseline_snapshot"])
    baseline_path.write_text(
        (ATLAS_FIXTURES / "baseline_corrupt.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    try:
        run_ci_gate(load_gate_config(config_path), dry_run=True)
    except GateConfigurationError as exc:
        assert "invalid JSON" in str(exc)
    else:
        raise AssertionError("Corrupt baseline unexpectedly passed validation.")


def test_snapshot_fixtures_cover_pass_warn_and_fail():
    baseline = EvaluationSnapshot.from_dict(
        json.loads((ATLAS_FIXTURES / "baseline_pass.json").read_text(encoding="utf-8"))
    )
    for candidate_name, expected in (
        ("candidate_pass.json", GateVerdict.PASS),
        ("candidate_warn.json", GateVerdict.WARN),
        ("candidate_fail.json", GateVerdict.FAIL),
    ):
        candidate = EvaluationSnapshot.from_dict(
            json.loads((ATLAS_FIXTURES / candidate_name).read_text(encoding="utf-8"))
        )
        result = evaluate_regression_gate(baseline, candidate, RegressionThresholds())
        assert result.verdict is expected


def test_latency_tolerance_scales_with_baseline():
    from evaluation.regression_gate import RegressionThresholds, compute_metric_deltas

    thresholds = RegressionThresholds()
    deltas, failures, _, _ = compute_metric_deltas(
        {"mean_latency_ms": 3000.0}, {"mean_latency_ms": 3200.0}, thresholds
    )
    assert not failures
    assert deltas["mean_latency_ms"].status.value == "OK"

    _, failures, _, _ = compute_metric_deltas(
        {"mean_latency_ms": 3000.0}, {"mean_latency_ms": 4000.0}, thresholds
    )
    assert failures
