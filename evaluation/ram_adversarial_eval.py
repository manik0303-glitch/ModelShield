"""CPU-testable FGSM/PGD evaluation adapter for RAM++ tag-suppression attacks."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.ram_metrics import (
    check_perturbation_budget_ram,
    check_pixel_range_ram,
    check_scores_finite_ram,
)
from evaluation.regression_gate import EvaluationMetadata, EvaluationSnapshot
from evaluation.semantic_consistency import _normalize_tags, compare_tag_sets
from evaluation.trust_flag import generate_trust_flag
from orchestrator.ram_attacks import resolve_scoring_fn, tag_suppression_attack
from orchestrator.ram_space import to_model_space


def _dataset_fingerprint(dataset_images: Sequence[Tuple[str, Image.Image]]) -> str:
    digest = hashlib.sha256()
    for name, image in dataset_images:
        name_bytes = str(name).encode("utf-8")
        pixels = image.convert("RGB").resize((384, 384)).tobytes()
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(pixels)
    return digest.hexdigest()


def _score_and_tags(model: torch.nn.Module, model_pixels: torch.Tensor):
    generate_tag = getattr(model, "generate_tag", None)
    if not callable(generate_tag):
        raise TypeError("RAM++ model must expose generate_tag(..., return_scores=True).")
    result = generate_tag(model_pixels, return_scores=True)
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError("RAM++ generate_tag must return tags, Chinese tags, and scores.")
    tag_batch, _, score_batch = result
    if not isinstance(tag_batch, (tuple, list)) or not tag_batch:
        raise ValueError("RAM++ generate_tag returned no English tag output.")
    scores = torch.as_tensor(score_batch)
    if scores.ndim == 2:
        if scores.shape[0] != 1:
            raise ValueError(f"Expected one score row, got shape {tuple(scores.shape)}.")
        scores = scores[0]
    if scores.ndim != 1 or scores.numel() == 0:
        raise ValueError(f"Expected a non-empty score vector, got shape {tuple(scores.shape)}.")
    tag_list = getattr(model, "tag_list", None)
    if (
        isinstance(tag_list, (str, bytes))
        or not hasattr(tag_list, "__len__")
        or not hasattr(tag_list, "__getitem__")
        or len(tag_list) != scores.numel()
    ):
        raise ValueError("RAM++ model tag_list must align with its returned scores.")
    tags = _normalize_tags(tag_batch[0])
    return tags, scores.detach().float(), [str(tag_list[index]) for index in range(len(tag_list))]


def _tags_from_scores(scores: torch.Tensor, tag_list: Sequence[str], threshold: float) -> List[str]:
    active = scores.detach().cpu() > float(threshold)
    return [tag_list[index] for index, is_active in enumerate(active.tolist()) if is_active]


def evaluate_ram_adversarial_snapshot(
    model: torch.nn.Module,
    dataset_images: Sequence[Tuple[str, Image.Image]],
    *,
    model_name: str,
    epsilon: float = 4.0 / 255.0,
    alpha: float = 1.0 / 255.0,
    pgd_steps: int = 10,
    threshold: float = 0.68,
    device: torch.device | str | None = None,
) -> Tuple[EvaluationSnapshot, Dict[str, Any]]:
    """Evaluate clean tags and genuine pixel-space FGSM/PGD suppression."""
    if not dataset_images:
        raise ValueError("Cannot adversarially evaluate an empty dataset.")
    if epsilon <= 0 or alpha <= 0 or pgd_steps <= 0:
        raise ValueError("epsilon, alpha, and pgd_steps must be positive.")
    target_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(target_device).eval()
    metric_sets: Dict[str, List[Dict[str, float]]] = {"fgsm": [], "pgd": []}
    trust_checks: Dict[str, Dict[str, Any]] = {}
    image_latencies: List[float] = []
    clean_counts: List[int] = []
    per_image: List[Dict[str, Any]] = []
    executed_test_keys = ["fgsm_tag_suppression", "pgd_tag_suppression", "evasion_goal"]

    for image_index, (name, image) in enumerate(dataset_images):
        rgb = image.convert("RGB").resize((384, 384))
        clean_pixels = to_tensor(rgb).unsqueeze(0).to(target_device)
        clean_model_pixels = to_model_space(clean_pixels)
        started = time.perf_counter()
        with torch.no_grad():
            clean_tags, clean_scores, tag_list = _score_and_tags(model, clean_model_pixels)
        image_latencies.append((time.perf_counter() - started) * 1000.0)
        clean_counts.append(len(clean_tags))

        scoring_fn, scoring_report = resolve_scoring_fn(
            model, target_device, clean_model_pixels, clean_scores
        )
        if scoring_fn is None:
            raise RuntimeError(
                f"Unable to validate a differentiable RAM++ scoring path for {name}: "
                f"{scoring_report.get('message', 'no compatible scoring function')}"
            )
        active_indices = [
            index
            for index, score in enumerate(clean_scores.tolist())
            if score > threshold
        ]
        image_evidence: Dict[str, Any] = {
            "image": Path(str(name)).name,
            "clean_tags": clean_tags,
            "scoring_path": scoring_report.get("name"),
            "attacks": {},
        }

        for attack_name, steps, step_size in (
            ("fgsm", 1, epsilon),
            ("pgd", pgd_steps, alpha),
        ):
            if active_indices:
                attack_result = tag_suppression_attack(
                    scoring_fn,
                    clean_pixels,
                    active_indices,
                    epsilon,
                    step_size,
                    steps,
                    target_device,
                )
                adversarial_pixels = attack_result["adversarial_pixels"].to(target_device)
                with torch.no_grad():
                    attacked_tags, attacked_scores, _ = _score_and_tags(
                        model, to_model_space(adversarial_pixels)
                    )
            else:
                attack_result = {
                    "loss_trace": [],
                    "grad_linf_trace": [],
                    "gradient_nonzero": False,
                }
                adversarial_pixels = clean_pixels.detach().cpu()
                attacked_tags, attacked_scores = clean_tags, clean_scores

            comparison = compare_tag_sets(clean_tags, attacked_tags)
            metric_sets[attack_name].append(
                {
                    "retention": float(comparison.tag_retention_rate),
                    "jaccard": float(comparison.overlap_ratio) * 100.0,
                    "semantic": float(comparison.semantic_consistency),
                    "tags_lost": float(comparison.tags_lost_count),
                    "new_tags": float(comparison.new_tags_count),
                    "agreement": 100.0 if comparison.overlap_ratio >= 0.5 else 0.0,
                }
            )
            raw_clean = clean_pixels.detach().cpu()
            raw_adv = adversarial_pixels.detach().cpu()
            checks = {
                "budget": check_perturbation_budget_ram(raw_clean, raw_adv, epsilon),
                "pixel_range": check_pixel_range_ram(raw_adv),
                "scores_finite": check_scores_finite_ram(attacked_scores),
            }
            for check_name, result in checks.items():
                trust_checks[f"{attack_name}_{check_name}_{image_index}"] = result
            image_evidence["attacks"][attack_name] = {
                "tags": attacked_tags,
                "retention": comparison.tag_retention_rate,
                "jaccard": comparison.overlap_ratio,
                "loss_trace": attack_result["loss_trace"],
                "gradient_nonzero": attack_result["gradient_nonzero"],
                "trust_checks": checks,
            }
        per_image.append(image_evidence)

    def mean(attack: str, key: str) -> float:
        values = [sample[key] for sample in metric_sets[attack]]
        return float(sum(values) / len(values))

    fgsm_metrics = {key: mean("fgsm", key) for key in metric_sets["fgsm"][0]}
    pgd_metrics = {key: mean("pgd", key) for key in metric_sets["pgd"][0]}
    semantic_tags: Dict[str, List[str]] = {
        "clean": [],
        "adversarial": [],
        "overlap": [],
        "lost": [],
        "new": [],
    }
    for image_evidence in per_image:
        clean_set = set(image_evidence["clean_tags"])
        pgd_set = set(image_evidence["attacks"]["pgd"]["tags"])
        semantic_tags["clean"].extend(sorted(clean_set))
        semantic_tags["adversarial"].extend(sorted(pgd_set))
        semantic_tags["overlap"].extend(sorted(clean_set.intersection(pgd_set)))
        semantic_tags["lost"].extend(sorted(clean_set.difference(pgd_set)))
        semantic_tags["new"].extend(sorted(pgd_set.difference(clean_set)))
    metrics = {
        "tag_retention_rate": pgd_metrics["retention"],
        "mean_jaccard_similarity": pgd_metrics["jaccard"],
        "tag_agreement_rate": pgd_metrics["agreement"],
        "mean_tag_retention_rate": pgd_metrics["retention"],
        "tags_lost_per_image": pgd_metrics["tags_lost"],
        "new_tags_per_image": pgd_metrics["new_tags"],
        "semantic_consistency": pgd_metrics["semantic"],
        "avg_tags_detected": float(sum(clean_counts) / len(clean_counts)),
        "mean_latency_ms": float(sum(image_latencies) / len(image_latencies)),
    }
    trust_flag = generate_trust_flag(trust_checks)
    dataset_hash = _dataset_fingerprint(dataset_images)
    snapshot = EvaluationSnapshot(
        metadata=EvaluationMetadata(
            model_name=model_name,
            dataset_name="RAM++ CI Benchmark",
            num_samples=len(dataset_images),
            epsilon=float(epsilon),
            alpha=float(alpha),
            pgd_steps=int(pgd_steps),
            random_start=False,
            timestamp=datetime.now(timezone.utc).isoformat(),
            task_type="ram_tagging",
            architecture="ram_plus_swin_large",
            evaluation_protocol="ram_adversarial_384_v1",
            extra={
                "perturbation_evaluated": True,
                "adversarial_evaluated": True,
                "perturbation_is_adversarial": True,
                "perturbation_method": "fgsm_pgd_tag_suppression",
                "perturbation_seed_rule": "deterministic_start_at_clean_image",
                "model_output_mode": "unmodified_model_output",
                "dataset_sha256": dataset_hash,
                "num_tags": len(getattr(model, "tag_list")),
                "fgsm_metrics": fgsm_metrics,
                "pgd_metrics": pgd_metrics,
            },
        ),
        metrics=metrics,
        trust_flag=trust_flag,
        gradient_masking={"status": "NOT_RUN", "summary": "Not part of this CI gate."},
        raw_checks=trust_checks,
        semantic_consistency={
            "clean_tags": semantic_tags["clean"],
            "adversarial_tags": semantic_tags["adversarial"],
            "overlap_tags": semantic_tags["overlap"],
            "lost_tags": semantic_tags["lost"],
            "new_tags": semantic_tags["new"],
            "overlap_ratio": pgd_metrics["jaccard"] / 100.0,
            "tags_lost_count": len(semantic_tags["lost"]),
            "new_tags_count": len(semantic_tags["new"]),
            "semantic_consistency": pgd_metrics["semantic"],
            "clean_tags_count": len(semantic_tags["clean"]),
            "adversarial_tags_count": len(semantic_tags["adversarial"]),
            "tag_retention_rate": pgd_metrics["retention"],
        },
    )
    return snapshot, {
        "dataset_sha256": dataset_hash,
        "fgsm_metrics": fgsm_metrics,
        "pgd_metrics": pgd_metrics,
        "per_image": per_image,
        "executed_tests": executed_test_keys,
    }
