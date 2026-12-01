"""Headless RAM++ security regression gate and command-line interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from PIL import Image

from evaluation.atlas_mapping import (
    ATLAS_REGISTRY,
    ATLAS_RELEASE,
    AtlasMappingError,
    validate_atlas_registry,
)
from evaluation.atlas_reporting import (
    build_atlas_evidence,
    export_atlas_report_json,
    export_atlas_report_markdown,
)
from evaluation.regression_gate import (
    EvaluationSnapshot,
    GateVerdict,
    RegressionGateResult,
    RegressionThresholds,
    evaluate_regression_gate,
    validate_snapshot_integrity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOL_VERSION = "1.0.0"
SNAPSHOT_OUTPUT = "rampp_gate_evidence.json"
MARKDOWN_OUTPUT = "rampp_gate_evidence.md"


class GateConfigurationError(ValueError):
    """Raised for invalid configuration, baseline, or runtime prerequisites."""


@dataclass(frozen=True)
class GateConfig:
    config_path: Path
    project_root: Path
    schema_version: str
    evaluation_mode: str
    atlas_release: str
    require_atlas_mapping: bool
    fail_on_warn: bool
    baseline_snapshot: Path
    candidate_mode: str
    checkpoint_env: str
    allow_official_candidate: bool
    dataset_dir: Path
    max_samples: int
    epsilon: float
    alpha: float
    pgd_steps: int
    evaluate_adversarial: bool
    thresholds: RegressionThresholds
    output_dir: Path


@dataclass
class GateRunResult:
    gate_result: RegressionGateResult
    evidence: Dict[str, Any]
    exit_code: int
    candidate_snapshot: Optional[EvaluationSnapshot] = None


def _reject_unknown_keys(obj: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(obj).difference(allowed))
    if unknown:
        raise GateConfigurationError(f"Unknown {context} key(s): {', '.join(unknown)}")


def _require_object(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise GateConfigurationError(f"{context} must be a JSON object.")
    return value


def _resolve_path(root: Path, value: Any, context: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise GateConfigurationError(f"{context} must be a non-empty path string.")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_gate_config(path: str | Path) -> GateConfig:
    """Load strict JSON configuration with RegressionThresholds defaults."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise GateConfigurationError(f"Configuration file not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateConfigurationError(f"Unable to read configuration {config_path}: {exc}") from exc
    data = _require_object(raw, "Configuration")
    root_keys = {
        "schema_version", "evaluation_mode", "atlas_release", "require_atlas_mapping",
        "fail_on_warn", "baseline_snapshot", "candidate", "dataset", "attack",
        "thresholds", "output_dir",
    }
    _reject_unknown_keys(data, root_keys, "configuration")
    root = PROJECT_ROOT

    schema_version = data.get("schema_version", "1.0")
    if schema_version != "1.0":
        raise GateConfigurationError(f"Unsupported schema_version: {schema_version!r}")
    mode = data.get("evaluation_mode", "adversarial_fgsm_pgd")
    if mode not in ("legacy_noise", "adversarial_fgsm_pgd"):
        raise GateConfigurationError("evaluation_mode must be legacy_noise or adversarial_fgsm_pgd.")
    atlas_release = data.get("atlas_release", ATLAS_RELEASE)
    if not isinstance(atlas_release, str) or not atlas_release.strip():
        raise GateConfigurationError("atlas_release must be a non-empty string.")
    for key in ("require_atlas_mapping", "fail_on_warn"):
        if key in data and not isinstance(data[key], bool):
            raise GateConfigurationError(f"{key} must be a boolean.")

    candidate = _require_object(data.get("candidate", {}), "candidate")
    _reject_unknown_keys(candidate, {"mode", "checkpoint_env", "allow_official_candidate"}, "candidate")
    candidate_mode = candidate.get("mode", "checkpoint")
    if candidate_mode not in ("checkpoint", "official"):
        raise GateConfigurationError("candidate.mode must be checkpoint or official.")
    checkpoint_env = candidate.get("checkpoint_env", "MODELSHIELD_RAM_CANDIDATE_CHECKPOINT")
    if not isinstance(checkpoint_env, str) or not checkpoint_env.strip():
        raise GateConfigurationError("candidate.checkpoint_env must be a non-empty string.")
    allow_official = candidate.get("allow_official_candidate", False)
    if not isinstance(allow_official, bool):
        raise GateConfigurationError("candidate.allow_official_candidate must be a boolean.")
    if candidate_mode == "official" and not allow_official:
        raise GateConfigurationError(
            "candidate.mode=official requires allow_official_candidate=true."
        )

    dataset = _require_object(data.get("dataset", {}), "dataset")
    _reject_unknown_keys(dataset, {"source", "dir_path", "max_samples"}, "dataset")
    if dataset.get("source", "directory") != "directory":
        raise GateConfigurationError("Only dataset.source=directory is supported.")
    dataset_dir = _resolve_path(root, dataset.get("dir_path", "data/test_ram_benchmark"), "dataset.dir_path")
    max_samples = dataset.get("max_samples", 8)
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
        raise GateConfigurationError("dataset.max_samples must be a positive integer.")

    attack = _require_object(data.get("attack", {}), "attack")
    _reject_unknown_keys(
        attack, {"epsilon", "alpha", "pgd_steps", "evaluate_adversarial"}, "attack"
    )
    epsilon = attack.get("epsilon", 4.0 / 255.0)
    alpha = attack.get("alpha", 1.0 / 255.0)
    pgd_steps = attack.get("pgd_steps", 10)
    evaluate_adversarial = attack.get("evaluate_adversarial", True)
    for label, value in (("epsilon", epsilon), ("alpha", alpha)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise GateConfigurationError(f"attack.{label} must be a finite positive number.")
    if isinstance(pgd_steps, bool) or not isinstance(pgd_steps, int) or pgd_steps <= 0:
        raise GateConfigurationError("attack.pgd_steps must be a positive integer.")
    if not isinstance(evaluate_adversarial, bool):
        raise GateConfigurationError("attack.evaluate_adversarial must be a boolean.")

    threshold_data = _require_object(data.get("thresholds", {}), "thresholds")
    threshold_fields = {item.name: item for item in fields(RegressionThresholds)}
    _reject_unknown_keys(threshold_data, set(threshold_fields), "thresholds")
    thresholds = RegressionThresholds()
    for key, value in threshold_data.items():
        field_type = type(getattr(thresholds, key))
        if field_type is bool:
            if not isinstance(value, bool):
                raise GateConfigurationError(f"thresholds.{key} must be a boolean.")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise GateConfigurationError(f"thresholds.{key} must be a finite number.")
        if field_type is not bool and value < 0:
            raise GateConfigurationError(f"thresholds.{key} cannot be negative.")
        setattr(thresholds, key, value)
    for maximum, warning in (
        ("max_pgd_map_drop", "warn_pgd_map_drop"),
        ("max_fgsm_map_drop", "warn_fgsm_map_drop"),
        ("max_tag_retention_drop", "warn_tag_retention_drop"),
        ("max_jaccard_drop", "warn_jaccard_drop"),
        ("max_agreement_drop", "warn_agreement_drop"),
        ("max_tags_lost_increase", "warn_tags_lost_increase"),
        ("max_new_tags_increase", "warn_new_tags_increase"),
    ):
        if getattr(thresholds, warning) > getattr(thresholds, maximum):
            raise GateConfigurationError(
                f"thresholds.{warning} cannot exceed thresholds.{maximum}."
            )

    output_value = data.get("output_dir", "ci_out")
    baseline = _resolve_path(root, data.get("baseline_snapshot"), "baseline_snapshot")
    output_dir = _resolve_path(root, output_value, "output_dir")
    return GateConfig(
        config_path=config_path,
        project_root=root,
        schema_version=schema_version,
        evaluation_mode=mode,
        atlas_release=atlas_release,
        require_atlas_mapping=data.get("require_atlas_mapping", True),
        fail_on_warn=data.get("fail_on_warn", False),
        baseline_snapshot=baseline,
        candidate_mode=candidate_mode,
        checkpoint_env=checkpoint_env,
        allow_official_candidate=allow_official,
        dataset_dir=dataset_dir,
        max_samples=max_samples,
        epsilon=float(epsilon),
        alpha=float(alpha),
        pgd_steps=pgd_steps,
        evaluate_adversarial=evaluate_adversarial,
        thresholds=thresholds,
        output_dir=output_dir,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_images_and_hash(dataset_dir: Path, max_samples: int):
    if not dataset_dir.is_dir():
        raise GateConfigurationError(f"Dataset directory not found: {dataset_dir}")
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(
        item for item in dataset_dir.iterdir()
        if item.is_file() and item.suffix.lower() in extensions
    )[:max_samples]
    if not files:
        raise GateConfigurationError(f"No supported images found in {dataset_dir}")
    digest = hashlib.sha256()
    images = []
    for file_path in files:
        try:
            with Image.open(file_path) as source:
                image = source.convert("RGB")
                resized = image.resize((384, 384))
                name_bytes = file_path.name.encode("utf-8")
                pixels = resized.tobytes()
        except Exception as exc:
            raise GateConfigurationError(f"Unable to read benchmark image {file_path.name}: {exc}") from exc
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(pixels)
        images.append((file_path.name, image))
    return images, digest.hexdigest()


def _provenance_path(config: GateConfig) -> Path:
    return config.baseline_snapshot.with_name("rampp_baseline_provenance.json")


def _load_baseline(
    config: GateConfig,
    *,
    validate_provenance: bool = True,
    require_checkpoint: bool = False,
):
    if not config.baseline_snapshot.is_file():
        raise GateConfigurationError(f"Baseline snapshot not found: {config.baseline_snapshot}")
    try:
        raw = json.loads(config.baseline_snapshot.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateConfigurationError(f"Baseline snapshot is invalid JSON: {exc}") from exc
    valid, errors, snapshot = validate_snapshot_integrity(raw, "Baseline")
    if not valid or snapshot is None:
        raise GateConfigurationError("Invalid baseline snapshot: " + "; ".join(errors))
    provenance_file = _provenance_path(config)
    if validate_provenance:
        if not provenance_file.is_file():
            raise GateConfigurationError(f"Baseline provenance not found: {provenance_file}")
        try:
            provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GateConfigurationError(f"Baseline provenance is invalid JSON: {exc}") from exc
        if not isinstance(provenance, dict) or provenance.get("schema_version") != "1.0":
            raise GateConfigurationError("Baseline provenance has an unsupported schema.")
        expected_hash = provenance.get("snapshot_sha256")
        actual_hash = _sha256_file(config.baseline_snapshot)
        if not isinstance(expected_hash, str) or expected_hash != actual_hash:
            raise GateConfigurationError("Baseline snapshot SHA-256 does not match provenance.")
        if provenance.get("atlas_release") != config.atlas_release:
            raise GateConfigurationError("Baseline ATLAS release does not match configuration.")
        if provenance.get("evaluation_mode") != config.evaluation_mode:
            raise GateConfigurationError("Baseline evaluation mode does not match configuration.")
        attack = provenance.get("attack", {})
        if (
            attack.get("epsilon") != config.epsilon
            or attack.get("alpha") != config.alpha
            or attack.get("pgd_steps") != config.pgd_steps
        ):
            raise GateConfigurationError("Baseline attack parameters do not match configuration.")
        _, configured_dataset_sha = _dataset_images_and_hash(
            config.dataset_dir, config.max_samples
        )
        if provenance.get("dataset_sha256") != configured_dataset_sha:
            raise GateConfigurationError("Baseline dataset fingerprint does not match configuration.")
        if snapshot.metadata.extra.get("dataset_sha256") != configured_dataset_sha:
            raise GateConfigurationError("Baseline snapshot dataset fingerprint does not match configuration.")
        checkpoint_hash = provenance.get("checkpoint_sha256")
        checkpoint_value = provenance.get("checkpoint_path")
        if (
            not isinstance(checkpoint_hash, str)
            or len(checkpoint_hash) != 64
            or any(char not in "0123456789abcdef" for char in checkpoint_hash.lower())
            or not isinstance(checkpoint_value, str)
            or not checkpoint_value
        ):
            raise GateConfigurationError("Baseline provenance is missing its checkpoint fingerprint.")
        checkpoint_path = Path(checkpoint_value)
        if not checkpoint_path.is_absolute():
            checkpoint_path = (config.project_root / checkpoint_path).resolve()
        if checkpoint_path.is_file():
            if _sha256_file(checkpoint_path) != checkpoint_hash:
                raise GateConfigurationError("Baseline checkpoint SHA-256 does not match provenance.")
        elif require_checkpoint:
            raise GateConfigurationError(f"Baseline checkpoint is not available: {checkpoint_path}")
    return snapshot, raw, _sha256_file(config.baseline_snapshot)


def _checkpoint_path(config: GateConfig, explicit_path: str | Path | None = None) -> Path:
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
    elif config.candidate_mode == "checkpoint":
        value = os.environ.get(config.checkpoint_env)
        if not value:
            raise GateConfigurationError(
                f"Candidate checkpoint is required; set {config.checkpoint_env} or use --candidate-checkpoint."
            )
        path = Path(value).expanduser()
    else:
        value = os.environ.get(config.checkpoint_env)
        if value:
            path = Path(value).expanduser()
        else:
            from config import get_ram_plus_paths
            path = get_ram_plus_paths()["checkpoint_path"]
    if not path.is_absolute():
        path = (config.project_root / path).resolve()
    if not path.is_file():
        raise GateConfigurationError(f"Candidate checkpoint not found: {path}")
    return path


def _load_candidate_model(config: GateConfig, checkpoint_path: Path):
    try:
        if config.candidate_mode == "official":
            import torch
            from config import get_ram_plus_paths

            upstream_path = get_ram_plus_paths()["ram_root"] / "upstream"
            if not upstream_path.is_dir():
                raise FileNotFoundError(f"Vendored RAM++ source not found: {upstream_path}")
            if str(upstream_path) not in sys.path:
                sys.path.insert(0, str(upstream_path))
            from ram.models import ram_plus

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            try:
                model = ram_plus(
                    pretrained=str(checkpoint_path),
                    vit="swin_l",
                    image_size=384,
                    stage="eval",
                ).to(device).eval()
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda":
                    raise
                torch.cuda.empty_cache()
                device = torch.device("cpu")
                model = ram_plus(
                    pretrained=str(checkpoint_path),
                    vit="swin_l",
                    image_size=384,
                    stage="eval",
                ).to(device).eval()
            info = {"architecture": "RAM++ official loader", "status": "Validated"}
        else:
            from model.ram_loader import load_ram_candidate_model

            model, _, device, info = load_ram_candidate_model(checkpoint_path)
    except Exception as exc:
        raise GateConfigurationError(f"Unable to load candidate checkpoint: {exc}") from exc
    return model, device, info


def _default_gate_result(verdict: GateVerdict, summary: str) -> RegressionGateResult:
    return RegressionGateResult(verdict=verdict, summary=summary)


def _trust_status(snapshot: EvaluationSnapshot) -> str:
    status = str((snapshot.trust_flag or {}).get("status", "")).upper()
    if status == "PASS":
        return "PASS"
    if status in ("WARN", "WARNING"):
        return "WARN"
    return "FAIL"


def _make_evidence(
    config: GateConfig,
    gate_result: RegressionGateResult,
    *,
    baseline_sha: str,
    baseline_snapshot: EvaluationSnapshot,
    candidate_snapshot: Optional[EvaluationSnapshot],
    candidate_path: Optional[Path],
    candidate_sha: Optional[str],
    executed_tests: list[str],
    test_statuses: Dict[str, str],
    mode: str,
    ci: bool,
) -> Dict[str, Any]:
    baseline_metrics = baseline_snapshot.metrics
    candidate_metrics = candidate_snapshot.metrics if candidate_snapshot else {}
    context = {
        "executed_tests": executed_tests,
        "test_statuses": test_statuses,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "checkpoint_sha256": {
            "baseline": baseline_snapshot.metadata.extra.get("checkpoint_sha256", "NOT_AVAILABLE"),
            "candidate": candidate_sha or "NOT_RUN",
        },
        "dataset_sha256": {
            "baseline": baseline_snapshot.metadata.extra.get("dataset_sha256", "NOT_AVAILABLE"),
            "candidate": (
                candidate_snapshot.metadata.extra.get("dataset_sha256", "NOT_RUN")
                if candidate_snapshot else "NOT_RUN"
            ),
        },
        "baseline_attack_metrics": {
            "fgsm": baseline_snapshot.metadata.extra.get("fgsm_metrics", {}),
            "pgd": baseline_snapshot.metadata.extra.get("pgd_metrics", {}),
        },
        "candidate_attack_metrics": {
            "fgsm": (
                candidate_snapshot.metadata.extra.get("fgsm_metrics", {})
                if candidate_snapshot else {}
            ),
            "pgd": (
                candidate_snapshot.metadata.extra.get("pgd_metrics", {})
                if candidate_snapshot else {}
            ),
        },
        "thresholds": config.thresholds,
        "trust_flag": candidate_snapshot.trust_flag if candidate_snapshot else "NOT_RUN",
        "provenance_warnings": (
            candidate_snapshot.metadata.extra.get("provenance_warnings", [])
            if candidate_snapshot else []
        ),
    }
    atlas = build_atlas_evidence(gate_result, ATLAS_REGISTRY, context)
    if config.require_atlas_mapping and atlas["coverage"]["unmapped"]:
        raise AtlasMappingError(
            "Unmapped executed ATLAS tests: " + ", ".join(atlas["coverage"]["unmapped"])
        )
    gate_verdict = gate_result.verdict.value
    exit_code = (
        1
        if gate_verdict == "FAIL" or (gate_verdict == "WARN" and config.fail_on_warn)
        else 0
    )
    if mode == "NOT_RUN":
        exit_code = 0
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tool": {"name": "ModelShield RAM++ CI Gate", "version": TOOL_VERSION},
        "atlas_release": config.atlas_release,
        "run": {
            "ci": ci,
            "commit_sha": os.environ.get("GITHUB_SHA", ""),
            "workflow_run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "mode": config.evaluation_mode,
            "status": mode,
        },
        "config": {
            "path": str(config.config_path.relative_to(config.project_root))
            if config.config_path.is_relative_to(config.project_root)
            else config.config_path.name,
            "sha256": _sha256_file(config.config_path),
        },
        "baseline": {
            "snapshot_path": str(config.baseline_snapshot.relative_to(config.project_root))
            if config.baseline_snapshot.is_relative_to(config.project_root)
            else config.baseline_snapshot.name,
            "snapshot_sha256": baseline_sha,
            "metadata": baseline_snapshot.metadata.to_dict(),
        },
        "candidate": {
            "checkpoint_path": (
                str(candidate_path.relative_to(config.project_root))
                if candidate_path and candidate_path.is_relative_to(config.project_root)
                else candidate_path.name if candidate_path else None
            ),
            "checkpoint_sha256": candidate_sha,
            "metadata": candidate_snapshot.metadata.to_dict() if candidate_snapshot else {},
        },
        "gate": gate_result.to_dict(),
        "atlas": atlas,
        "verdict": {"gate": mode if mode == "NOT_RUN" else gate_verdict, "exit_code": exit_code},
    }


def _write_evidence(
    output_dir: Path, gate_result: RegressionGateResult, evidence: Dict[str, Any]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / SNAPSHOT_OUTPUT
    markdown_path = output_dir / MARKDOWN_OUTPUT
    json_path.write_text(export_atlas_report_json(gate_result, evidence), encoding="utf-8")
    markdown_path.write_text(export_atlas_report_markdown(gate_result, evidence), encoding="utf-8")


def _write_baseline(
    config: GateConfig,
    snapshot: EvaluationSnapshot,
    checkpoint_path: Path,
    dataset_sha256: str,
    *,
    force: bool,
) -> None:
    provenance_path = _provenance_path(config)
    if not force and (config.baseline_snapshot.exists() or provenance_path.exists()):
        raise GateConfigurationError(
            "Refusing to overwrite an existing baseline; pass --force after review."
        )
    valid, errors, _ = validate_snapshot_integrity(snapshot, "Generated baseline")
    if not valid:
        raise GateConfigurationError("Generated baseline failed validation: " + "; ".join(errors))
    config.baseline_snapshot.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = _sha256_file(checkpoint_path)
    snapshot.metadata.extra.update(
        {
            "checkpoint_name": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_hash,
            "model_output_mode": "unmodified_model_output",
        }
    )
    snapshot_bytes = (json.dumps(snapshot.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    config.baseline_snapshot.write_bytes(snapshot_bytes)
    provenance = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": config.evaluation_mode,
        "atlas_release": config.atlas_release,
        "tool_version": TOOL_VERSION,
        "checkpoint_path": (
            checkpoint_path.relative_to(config.project_root).as_posix()
            if checkpoint_path.is_relative_to(config.project_root)
            else checkpoint_path.name
        ),
        "checkpoint_sha256": checkpoint_hash,
        "dataset_dir": (
            config.dataset_dir.relative_to(config.project_root).as_posix()
            if config.dataset_dir.is_relative_to(config.project_root)
            else config.dataset_dir.name
        ),
        "dataset_sha256": dataset_sha256,
        "attack": {
            "epsilon": config.epsilon,
            "alpha": config.alpha,
            "pgd_steps": config.pgd_steps,
        },
        "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_ci_gate(
    config: GateConfig,
    output_dir: str | Path | None = None,
    *,
    candidate_checkpoint: str | Path | None = None,
    candidate_snapshot: EvaluationSnapshot | None = None,
    dry_run: bool = False,
) -> GateRunResult:
    """Run the configured gate, or validate and emit NOT_RUN evidence."""
    validate_atlas_registry()
    if config.atlas_release != ATLAS_RELEASE:
        raise GateConfigurationError(
            f"Configuration pins {config.atlas_release}, but this registry is {ATLAS_RELEASE}."
        )
    baseline, _, baseline_sha = _load_baseline(
        config, require_checkpoint=not dry_run
    )
    images, dataset_sha = _dataset_images_and_hash(config.dataset_dir, config.max_samples)
    if baseline.metadata.extra.get("dataset_sha256") not in (None, dataset_sha):
        raise GateConfigurationError("Baseline dataset fingerprint does not match the configured benchmark.")
    output_path = Path(output_dir).resolve() if output_dir else config.output_dir
    if not output_path.is_absolute():
        output_path = (config.project_root / output_path).resolve()

    if dry_run:
        candidate_value = (
            str(candidate_checkpoint)
            if candidate_checkpoint is not None
            else os.environ.get(config.checkpoint_env)
        )
        if candidate_value:
            candidate_path = Path(candidate_value).expanduser()
            if not candidate_path.is_absolute():
                candidate_path = (config.project_root / candidate_path).resolve()
            if not candidate_path.is_file():
                raise GateConfigurationError(
                    f"Configured candidate checkpoint not found: {candidate_path}"
                )
        not_run = _default_gate_result(GateVerdict.WARN, "NOT_RUN: configuration and baseline validation succeeded.")
        statuses = {
            key: "NOT_RUN"
            for key in (
                "fgsm_tag_suppression", "pgd_tag_suppression", "evasion_goal",
                "checkpoint_provenance", "model_integrity", "adaptive_eot_bpda",
            )
        }
        evidence = _make_evidence(
            config,
            not_run,
            baseline_sha=baseline_sha,
            baseline_snapshot=baseline,
            candidate_snapshot=None,
            candidate_path=None,
            candidate_sha=None,
            executed_tests=[],
            test_statuses=statuses,
            mode="NOT_RUN",
            ci=bool(os.environ.get("CI")),
        )
        _write_evidence(output_path, not_run, evidence)
        return GateRunResult(not_run, evidence, 0)

    checkpoint_path = _checkpoint_path(config, candidate_checkpoint)
    candidate_sha = _sha256_file(checkpoint_path)
    raw_results: Dict[str, Any] = {}
    if candidate_snapshot is None:
        model, device, model_info = _load_candidate_model(config, checkpoint_path)
        if config.evaluation_mode == "adversarial_fgsm_pgd":
            from evaluation.ram_adversarial_eval import evaluate_ram_adversarial_snapshot

            candidate_snapshot, raw_results = evaluate_ram_adversarial_snapshot(
                model,
                images,
                model_name="Candidate_RAM++",
                epsilon=config.epsilon,
                alpha=config.alpha,
                pgd_steps=config.pgd_steps,
                device=device,
            )
        else:
            from evaluation.ram_eval import evaluate_ram_model_live

            candidate_snapshot, raw_results = evaluate_ram_model_live(
                model=model,
                preprocess=None,
                model_name="Candidate_RAM++",
                dataset_images=images,
                dataset_name="RAM++ CI Benchmark",
                epsilon=config.epsilon,
                evaluate_adversarial=config.evaluate_adversarial,
                device=device,
                checkpoint_name=str(checkpoint_path.name),
            )
            raw_results["candidate_model_info"] = model_info

    candidate_snapshot.metadata.extra.update(
        {
            "checkpoint_name": checkpoint_path.name,
            "checkpoint_sha256": candidate_sha,
            "model_output_mode": "unmodified_model_output",
        }
    )
    executed = list(raw_results.get("executed_tests", []))
    if config.evaluation_mode == "legacy_noise":
        executed = ["checkpoint_provenance", "model_integrity"]
        statuses = {
            "fgsm_tag_suppression": "NOT_RUN",
            "pgd_tag_suppression": "NOT_RUN",
            "evasion_goal": "NOT_RUN",
            "checkpoint_provenance": "PASS",
            "model_integrity": _trust_status(candidate_snapshot),
            "adaptive_eot_bpda": "NOT_RUN",
        }
    else:
        executed.extend(["checkpoint_provenance", "model_integrity"])
        statuses = {
            "checkpoint_provenance": "PASS",
            "model_integrity": _trust_status(candidate_snapshot),
            "adaptive_eot_bpda": "NOT_RUN",
        }
    gate_result = evaluate_regression_gate(baseline, candidate_snapshot, config.thresholds)
    if config.evaluation_mode == "legacy_noise":
        statuses["fgsm_tag_suppression"] = "NOT_RUN"
        statuses["pgd_tag_suppression"] = "NOT_RUN"
    evidence = _make_evidence(
        config,
        gate_result,
        baseline_sha=baseline_sha,
        baseline_snapshot=baseline,
        candidate_snapshot=candidate_snapshot,
        candidate_path=checkpoint_path,
        candidate_sha=candidate_sha,
        executed_tests=executed,
        test_statuses=statuses,
        mode="EXECUTED",
        ci=bool(os.environ.get("CI")),
    )
    exit_code = evidence["verdict"]["exit_code"]
    evidence["verdict"]["gate"] = gate_result.verdict.value
    _write_evidence(output_path, gate_result, evidence)
    return GateRunResult(gate_result, evidence, exit_code, candidate_snapshot)


def write_baseline(
    config: GateConfig,
    *,
    candidate_checkpoint: str | Path | None = None,
    force: bool = False,
) -> None:
    """Generate an explicitly requested baseline snapshot and provenance record."""
    validate_atlas_registry()
    if config.atlas_release != ATLAS_RELEASE:
        raise GateConfigurationError(f"Registry release mismatch: {config.atlas_release}")
    checkpoint = _checkpoint_path(config, candidate_checkpoint)
    images, dataset_sha = _dataset_images_and_hash(config.dataset_dir, config.max_samples)
    model, device, _ = _load_candidate_model(config, checkpoint)
    if config.evaluation_mode == "adversarial_fgsm_pgd":
        from evaluation.ram_adversarial_eval import evaluate_ram_adversarial_snapshot

        snapshot, _ = evaluate_ram_adversarial_snapshot(
            model,
            images,
            model_name="Frozen_RAM++_Baseline",
            epsilon=config.epsilon,
            alpha=config.alpha,
            pgd_steps=config.pgd_steps,
            device=device,
        )
    else:
        from evaluation.ram_eval import evaluate_ram_model_live

        snapshot, _ = evaluate_ram_model_live(
            model=model,
            preprocess=None,
            model_name="Frozen_RAM++_Baseline",
            dataset_images=images,
            dataset_name="RAM++ CI Benchmark",
            epsilon=config.epsilon,
            evaluate_adversarial=config.evaluate_adversarial,
            device=device,
            checkpoint_name=checkpoint.name,
        )
    _write_baseline(config, snapshot, checkpoint, dataset_sha, force=force)


def _dry_run_baseline(config: GateConfig) -> None:
    _load_baseline(config, require_checkpoint=True)
    _dataset_images_and_hash(config.dataset_dir, config.max_samples)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the headless ModelShield RAM++ CI gate.")
    parser.add_argument("--config", required=True, help="Path to gate JSON configuration.")
    parser.add_argument("--output-dir", help="Override the configured evidence output directory.")
    parser.add_argument("--baseline", help="Override the baseline snapshot path.")
    parser.add_argument("--candidate-checkpoint", help="Candidate RAM++ checkpoint path.")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--write-baseline", action="store_true", help="Generate a reviewed baseline.")
    run_mode.add_argument("--dry-run", action="store_true", help="Validate config/baseline without loading a model.")
    run_mode.add_argument("--check-baseline", action="store_true", help="Validate baseline and provenance only.")
    parser.add_argument("--force", action="store_true", help="Allow baseline overwrite.")
    parser.add_argument("--verbose", action="store_true", help="Print additional run metadata.")
    parser.add_argument("--atlas-release", help="Override the pinned ATLAS release.")
    args = parser.parse_args(argv)
    try:
        if args.force and not args.write_baseline:
            raise GateConfigurationError("--force is only valid with --write-baseline.")
        config = load_gate_config(args.config)
        if args.baseline:
            config = GateConfig(
                **{
                    **config.__dict__,
                    "baseline_snapshot": _resolve_path(config.project_root, args.baseline, "--baseline"),
                }
            )
        if args.atlas_release:
            config = GateConfig(**{**config.__dict__, "atlas_release": args.atlas_release})
        if args.check_baseline:
            _dry_run_baseline(config)
            print("Baseline snapshot, provenance, and benchmark configuration are valid.")
            return 0
        if args.write_baseline:
            write_baseline(config, candidate_checkpoint=args.candidate_checkpoint, force=args.force)
            print(f"Wrote baseline snapshot: {config.baseline_snapshot}")
            print(f"Wrote baseline provenance: {_provenance_path(config)}")
            return 0
        result = run_ci_gate(
            config,
            output_dir=args.output_dir,
            candidate_checkpoint=args.candidate_checkpoint,
            dry_run=args.dry_run,
        )
        if result.evidence["verdict"]["gate"] == "NOT_RUN":
            print(result.gate_result.summary)
        else:
            print(f"{result.evidence['verdict']['gate']}: {result.gate_result.summary}")
        if args.verbose:
            print(f"Evidence: {Path(args.output_dir or config.output_dir) / SNAPSHOT_OUTPUT}")
            print(f"ATLAS coverage: {result.evidence['atlas']['coverage']}")
        return result.exit_code
    except (GateConfigurationError, AtlasMappingError, OSError, ValueError, RuntimeError) as exc:
        print(f"ModelShield CI gate error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ModelShield CI gate unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
