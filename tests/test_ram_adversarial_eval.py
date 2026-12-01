import torch
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor

from evaluation.ram_adversarial_eval import evaluate_ram_adversarial_snapshot
from evaluation.regression_gate import (
    RegressionThresholds,
    evaluate_regression_gate,
    validate_snapshot_integrity,
)
from orchestrator.ram_space import to_model_space


class TinyTagModel(nn.Module):
    tag_list = ["tag_a", "tag_b", "tag_c", "tag_d"]

    def __init__(self, slope=4.0, offset=0.0):
        super().__init__()
        self.slope = slope
        self.offset = offset

    def generate_tag(self, images, return_scores=False):
        mean = images.flatten(1).mean(dim=1)
        first = (mean - 0.20) * self.slope + 1.5 + self.offset
        scores = torch.sigmoid(
            torch.stack(
                [
                    first,
                    first - 0.2,
                    first - 0.4,
                    first - 0.6,
                ],
                dim=1,
            )
        )
        tags = [
            " | ".join(
                tag for tag, active in zip(self.tag_list, row.tolist()) if active > 0.68
            )
            for row in scores
        ]
        if return_scores:
            return tags, ["" for _ in tags], scores
        return tags, ["" for _ in tags]

    def forward(self, images):
        return self.generate_tag(images, return_scores=True)[2]


def test_cpu_adapter_produces_valid_adversarial_snapshot_and_budget_checks():
    images = [("fixture.png", Image.new("RGB", (16, 16), (128, 128, 128)))]
    snapshot, evidence = evaluate_ram_adversarial_snapshot(
        TinyTagModel(slope=60.0), images, model_name="tiny", device="cpu", pgd_steps=10
    )

    valid, errors, _ = validate_snapshot_integrity(snapshot, "Tiny")
    assert valid, errors
    assert snapshot.metadata.extra["perturbation_is_adversarial"] is True
    assert evidence["executed_tests"][:2] == ["fgsm_tag_suppression", "pgd_tag_suppression"]
    assert all(
        check["passed"]
        for checks in snapshot.raw_checks.values()
        for check in [checks]
    )
    assert snapshot.metrics["tag_retention_rate"] < 100.0


def test_degraded_model_loses_clean_tags_and_gate_detects_regression():
    images = [("fixture.png", Image.new("RGB", (16, 16), (128, 128, 128)))]
    reference_pixels = to_tensor(images[0][1].resize((384, 384))).unsqueeze(0)
    reference_mean = float(to_model_space(reference_pixels).mean().item())
    degraded_offset = -(60.0 - 4.0) * (reference_mean - 0.20)
    baseline, _ = evaluate_ram_adversarial_snapshot(
        TinyTagModel(), images, model_name="baseline", device="cpu", pgd_steps=10
    )
    degraded, _ = evaluate_ram_adversarial_snapshot(
        TinyTagModel(slope=60.0, offset=degraded_offset),
        images,
        model_name="degraded",
        device="cpu",
        pgd_steps=10,
    )

    assert degraded.metrics["avg_tags_detected"] == baseline.metrics["avg_tags_detected"]
    assert degraded.metadata.extra["pgd_metrics"]["retention"] < baseline.metadata.extra["pgd_metrics"]["retention"]
    assert evaluate_regression_gate(
        baseline, degraded, RegressionThresholds()
    ).verdict.value == "FAIL"
