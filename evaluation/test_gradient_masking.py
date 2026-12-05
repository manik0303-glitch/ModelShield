import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks.loss_utils import InputGradientUnavailableError
from evaluation.gradient_masking import (
    compute_gradient_health,
    evaluate_loss_landscape_ray,
    evaluate_pgd_restarts,
    evaluate_attack_strength_consistency,
    evaluate_fgsm_vs_pgd,
    evaluate_random_search_baseline,
    analyze_gradient_masking,
)


class DummyLinearModel(nn.Module):
    """Simple differentiable linear model for CIFAR-like images (3, 32, 32) -> 10 classes."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        return self.fc(flat)


class DummyZeroGradModel(nn.Module):
    """Model that detaches input, producing zero gradients (classic gradient masking)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        flat = x.detach().view(x.size(0), -1)
        return self.fc(flat)


class DummyNonFiniteGradModel(nn.Module):
    """Model that introduces NaN into the loss graph."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        # Taking sqrt of negative number connected to x produces NaN gradients
        nan_val = (x - 100.0).sqrt().view(x.size(0), -1)
        return self.fc(nan_val)


def _assert_json_serializable(val):
    if isinstance(val, dict):
        for k, v in val.items():
            assert isinstance(k, str), f"Dictionary key must be string, got {type(k)}"
            _assert_json_serializable(v)
    elif isinstance(val, list):
        for item in val:
            _assert_json_serializable(item)
    elif isinstance(val, tuple):
        for item in val:
            _assert_json_serializable(item)
    else:
        assert isinstance(val, (int, float, str, bool, type(None))), (
            f"Expected primitive JSON-serializable type, got {type(val)}: {val}"
        )
        assert not isinstance(val, torch.Tensor), "PyTorch Tensor found in result!"


def test_gradient_health_normal():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])

    res = compute_gradient_health(model, images, labels)
    assert res["status"] == "OK"
    assert res["non_finite"] is False
    assert res["median_l2_norm"] is not None
    assert res["median_l2_norm"] > 0.0


def test_gradient_health_zero_grad():
    model = DummyZeroGradModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])

    res = compute_gradient_health(model, images, labels)
    assert res["status"] == "SUSPICIOUS"
    assert res["median_l2_norm"] is None
    assert res["median_near_zero_fraction"] is None


def test_gradient_health_non_finite():
    model = DummyNonFiniteGradModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])

    res = compute_gradient_health(model, images, labels)
    assert res["status"] == "ERROR"
    assert res["non_finite"] is True


def test_loss_landscape_ray():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    mask = torch.tensor([True, True, True, True])

    epsilon = 8 / 255
    res = evaluate_loss_landscape_ray(model, images, labels, mask, epsilon=epsilon)
    assert res["status"] == "OK"
    assert res["alphas"] == pytest.approx([
        scale * epsilon
        for scale in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    ])
    assert len(res["losses"]) == len(res["alphas"])
    assert res["losses"][0] == pytest.approx(F.cross_entropy(model(images), labels).item(), abs=1e-6)
    assert res["losses"][-1] > res["losses"][0]
    assert res["slope"] == pytest.approx(res["losses"][-1] - res["losses"][0], abs=2e-6)


def test_loss_landscape_ray_accepts_custom_alphas():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    mask = torch.tensor([True, True, True, True])

    res = evaluate_loss_landscape_ray(model, images, labels, mask, alphas=[0.0, 0.01, 0.02])
    assert res["status"] == "OK"
    assert res["alphas"] == [0.0, 0.01, 0.02]
    assert len(res["losses"]) == 3


def test_pgd_restarts():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    mask = torch.tensor([True, True, True, True])

    res = evaluate_pgd_restarts(
        model=model,
        images=images,
        labels=labels,
        clean_correct_mask=mask,
        restarts=2,
        baseline_pgd_asr=50.0,
    )
    assert res["status"] in ("OK", "SUSPICIOUS")
    assert len(res["restart_success_rates"]) == 2
    assert res["restart_success_rates"][0] == 50.0


def test_single_restart_does_not_claim_stability():
    model = DummyLinearModel()
    images = torch.rand(1, 3, 32, 32)
    labels = torch.tensor([0])
    result = evaluate_pgd_restarts(
        model, images, labels, torch.tensor([True]), restarts=1, baseline_pgd_asr=0.0
    )
    assert result["status"] == "NOT_RUN"
    assert result["spread_percentage_points"] is None


def test_fast_diagnostics_mark_skipped_sweeps_as_not_run():
    model = DummyLinearModel()
    images = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        labels = model(images).argmax(dim=1)
    result = analyze_gradient_masking(
        model, images, labels, pgd_steps=1, fast_mode=True, run_random_search=False
    )
    assert result["signals"]["attack_strength_consistency"]["status"] == "NOT_RUN"
    assert result["signals"]["pgd_restart_sensitivity"]["status"] == "NOT_RUN"
    assert result["signals"]["gradient_free_baseline"]["random_search_success_rate"] is None
    assert result["status"] in ("WARNING", "INCONCLUSIVE")


def test_fgsm_vs_pgd_discrepancy():
    # PGD >= FGSM (Normal)
    ok_res = evaluate_fgsm_vs_pgd(fgsm_asr=30.0, pgd_asr=50.0)
    assert ok_res["status"] == "OK"

    # FGSM significantly outperforms PGD (Suspicious)
    susp_res = evaluate_fgsm_vs_pgd(fgsm_asr=60.0, pgd_asr=30.0)
    assert susp_res["status"] == "SUSPICIOUS"


def test_random_search_baseline():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    mask = torch.tensor([True, True, True, True])

    res = evaluate_random_search_baseline(
        model=model,
        images=images,
        labels=labels,
        clean_correct_mask=mask,
        epsilon=8/255,
        pgd_asr=50.0,
        num_samples=5,
    )
    assert res["status"] in ("OK", "SUSPICIOUS")
    assert "random_search_success_rate" in res


def test_analyze_gradient_masking_zero_clean_correct():
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    # Ensure no label matches the actual prediction
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    wrong_labels = (preds + 1) % 10

    res = analyze_gradient_masking(
        model=model,
        images=images,
        labels=wrong_labels,
    )
    assert res["status"] == "INCONCLUSIVE"
    assert res["metadata"]["clean_correct_count"] == 0
    assert res["signals"]["gradient_health"]["median_l2_norm"] is not None
    _assert_json_serializable(res)


@pytest.mark.parametrize("frozen", [False, True], ids=["trainable", "frozen"])
def test_analyze_gradient_masking_masked_model(frozen):
    model = DummyZeroGradModel()
    if frozen:
        model.requires_grad_(False)
    images = torch.rand(8, 3, 32, 32)
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    # Give it matching labels so clean accuracy is 100%
    labels = preds.clone()

    res = analyze_gradient_masking(
        model=model,
        images=images,
        labels=labels,
        pgd_steps=5,
        pgd_restarts=1,
    )
    assert res["status"] == "WARNING"
    assert len(res["warning_reasons"]) > 0
    assert res["signals"]["gradient_health"]["status"] == "SUSPICIOUS"
    assert "unavailable" in res["summary"].lower()
    _assert_json_serializable(res)


def test_analyze_gradient_masking_output_serializability():
    model = DummyLinearModel()
    images = torch.rand(8, 3, 32, 32)
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    labels = preds.clone()

    res = analyze_gradient_masking(
        model=model,
        images=images,
        labels=labels,
        pgd_steps=5,
        pgd_restarts=2,
    )
    assert res["status"] in ("WARNING", "NO_STRONG_SIGNAL")
    _assert_json_serializable(res)


def test_gradient_health_batch_size_does_not_change_per_sample_norm():
    model = DummyLinearModel()
    image = torch.rand(1, 3, 32, 32)
    one = compute_gradient_health(model, image, torch.tensor([0]))
    repeated = compute_gradient_health(model, image.repeat(4, 1, 1, 1), torch.zeros(4, dtype=torch.long))
    assert repeated["median_l2_norm"] == pytest.approx(one["median_l2_norm"], rel=1e-5)


def test_diagnostic_baselines_are_recomputed_on_capped_batch(monkeypatch):
    import evaluation.gradient_masking as gm
    model = DummyLinearModel()
    images = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        labels = model(images).argmax(dim=1)
    seen = []

    def attack(model, images, labels, **kwargs):
        seen.append(len(images))
        return images

    monkeypatch.setattr(gm, "fgsm_attack", attack)
    monkeypatch.setattr(gm, "pgd_attack", attack)
    result = gm.analyze_gradient_masking(
        model, images, labels, max_diagnostic_samples=2, pgd_steps=1,
        fast_mode=True, run_random_search=False,
    )
    assert seen == [2, 2]
    assert result["metadata"]["sample_count"] == 2
    assert result["signals"]["fgsm_vs_pgd"]["fgsm_success_rate"] == 0
    assert result["signals"]["fgsm_vs_pgd"]["pgd_success_rate"] == 0
    assert result["status"] == "INCONCLUSIVE"


def test_loss_ray_error_is_reported_in_overall_warning(monkeypatch):
    import evaluation.gradient_masking as gm
    model = DummyLinearModel()
    images = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        labels = model(images).argmax(dim=1)
    monkeypatch.setattr(gm, "evaluate_loss_landscape_ray", lambda **kwargs: {
        "status": "ERROR", "details": "ray failed", "alphas": [], "losses": [], "slope": None,
    })
    result = gm.analyze_gradient_masking(
        model, images, labels, pgd_steps=1, fast_mode=True, run_random_search=False
    )
    assert result["status"] == "WARNING"
    assert any("ray failed" in reason for reason in result["warning_reasons"])


def test_strength_sweep_does_not_invent_zero_when_gradient_disappears():
    model = DummyZeroGradModel()
    images = torch.rand(1, 3, 32, 32)
    with pytest.raises(InputGradientUnavailableError):
        evaluate_attack_strength_consistency(model, images, torch.tensor([0]), torch.tensor([True]))


def test_restart_rejects_nonfinite_attack_images(monkeypatch):
    import evaluation.gradient_masking as gm
    monkeypatch.setattr(gm, "pgd_attack", lambda **kwargs: torch.full_like(kwargs["images"], float("nan")))
    with pytest.raises(ValueError, match="Non-finite PGD restart images"):
        evaluate_pgd_restarts(
            DummyLinearModel(), torch.rand(1, 3, 32, 32), torch.tensor([0]),
            torch.tensor([True]), restarts=2,
        )


if __name__ == "__main__":
    pytest.main(["-v", __file__])
