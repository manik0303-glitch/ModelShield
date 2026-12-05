import math
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn.functional as F

from attacks.fgsm import fgsm_attack
from attacks.loss_utils import InputGradientUnavailableError
from attacks.pgd import pgd_attack


def _require_finite(value: torch.Tensor, description: str) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite {description} during gradient-masking diagnostics.")


def compute_gradient_health(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    loss_fn=None,
    multi_label: bool = False,
) -> Dict[str, Any]:
    """
    Computes per-sample input gradient statistics to diagnose vanishing,
    exploding, non-finite, or zeroed gradients.
    """
    default_loss = loss_fn is None
    if default_loss:
        if multi_label:
            loss_fn = lambda o, l: F.binary_cross_entropy_with_logits(o, l.float())
        else:
            loss_fn = lambda o, l: F.cross_entropy(o, l.long())

    was_training = model.training
    model.eval()

    images_clone = images.clone().detach().requires_grad_(True)
    try:
        model.zero_grad(set_to_none=True)
        outputs = model(images_clone)
        loss = loss_fn(outputs, labels)
        grads = (
            torch.autograd.grad(loss, images_clone, allow_unused=True)[0]
            if loss.requires_grad else None
        )
    except Exception as exc:
        if was_training:
            model.train()
        return {
            "status": "ERROR",
            "median_l2_norm": None,
            "median_mean_abs": None,
            "median_near_zero_fraction": None,
            "non_finite": None,
            "details": f"Failed to compute input gradients: {exc}",
        }
    finally:
        if was_training:
            model.train()

    if grads is None:
        return {
            "status": "SUSPICIOUS",
            "median_l2_norm": None,
            "median_mean_abs": None,
            "median_near_zero_fraction": None,
            "non_finite": False,
            "input_disconnected": True,
            "details": "Input gradients are disconnected/None (non-differentiable model path).",
        }

    # Default losses average over the batch; undo that scaling for each sample.
    batch_size = images.shape[0]
    if default_loss:
        grads = grads * batch_size
    l2_norms = []
    mean_abs_list = []
    near_zero_fractions = []
    has_non_finite = False

    for i in range(batch_size):
        g = grads[i]
        if not torch.isfinite(g).all().item():
            has_non_finite = True
            continue

        l2 = torch.norm(g, p=2).item()
        mean_abs = g.abs().mean().item()
        near_zero_frac = (g.abs() < 1e-7).float().mean().item()

        l2_norms.append(l2)
        mean_abs_list.append(mean_abs)
        near_zero_fractions.append(near_zero_frac)

    if has_non_finite or len(l2_norms) == 0:
        return {
            "status": "ERROR",
            "median_l2_norm": None,
            "median_mean_abs": None,
            "median_near_zero_fraction": None,
            "non_finite": True,
            "details": "Non-finite (NaN or Inf) values detected in input gradients.",
        }

    l2_norms.sort()
    mean_abs_list.sort()
    near_zero_fractions.sort()

    mid = len(l2_norms) // 2
    median_l2 = float(l2_norms[mid])
    median_mean_abs = float(mean_abs_list[mid])
    median_near_zero = float(near_zero_fractions[mid])

    # Heuristics are scale-dependent, particularly for multi-label mean losses.
    is_suspicious = (median_l2 < 1e-5) or (median_near_zero > 0.90)

    if is_suspicious:
        details = (
            f"Suspiciously small or sparse input gradients: "
            f"median L2 norm = {median_l2:.2e}, "
            f"near-zero element fraction = {median_near_zero * 100:.1f}%."
        )
        status = "SUSPICIOUS"
    else:
        details = (
            f"Healthy input gradients: median L2 norm = {median_l2:.4f}, "
            f"mean abs = {median_mean_abs:.6f}."
        )
        status = "OK"

    return {
        "status": status,
        "median_l2_norm": median_l2,
        "median_mean_abs": median_mean_abs,
        "median_near_zero_fraction": round(median_near_zero, 4),
        "non_finite": False,
        "details": details,
    }


def evaluate_loss_landscape_ray(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    clean_correct_mask: torch.Tensor,
    epsilon: float = 8 / 255,
    alphas: Optional[List[float]] = None,
    loss_fn=None,
    multi_label: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates loss along the 1D direction of the gradient ray:
    x(alpha) = clamp(x + alpha * sign(grad_x L), 0, 1).
    Computes an input gradient followed by forward passes.
    """
    if loss_fn is None:
        if multi_label:
            loss_fn = lambda o, l: F.binary_cross_entropy_with_logits(o, l.float())
        else:
            loss_fn = lambda o, l: F.cross_entropy(o, l.long())

    if alphas is None:
        alphas = [0.0, 0.25 * epsilon, 0.5 * epsilon, 0.75 * epsilon, 1.0 * epsilon, 1.25 * epsilon, 1.5 * epsilon]

    eligible_count = int(clean_correct_mask.sum().item())
    if eligible_count == 0:
        return {
            "status": "NOT_AVAILABLE",
            "alphas": [float(a) for a in alphas],
            "losses": [],
            "slope": None,
            "details": "No clean-correct samples available for loss ray evaluation.",
        }

    sub_images = images[clean_correct_mask]
    sub_labels = labels[clean_correct_mask]

    # Compute sign of input gradient
    x_in = sub_images.clone().detach().requires_grad_(True)
    try:
        model.zero_grad(set_to_none=True)
        out = model(x_in)
        loss = loss_fn(out, sub_labels)
        grad = torch.autograd.grad(loss, x_in, allow_unused=True)[0] if loss.requires_grad else None
    except Exception as exc:
        return {
            "status": "ERROR",
            "alphas": [float(a) for a in alphas],
            "losses": [],
            "slope": None,
            "details": f"Failed gradient calculation for loss ray: {exc}",
        }

    if grad is None:
        return {
            "status": "SUSPICIOUS",
            "alphas": [float(a) for a in alphas],
            "losses": [],
            "slope": None,
            "details": "Model path is non-differentiable; directional loss cannot be computed.",
        }
    if not torch.isfinite(grad).all():
        return {
            "status": "ERROR", "alphas": [float(a) for a in alphas],
            "losses": [], "slope": None, "details": "Non-finite input gradient in loss ray.",
        }

    grad_sign = grad.sign()
    losses = []

    model.eval()
    with torch.no_grad():
        for a in alphas:
            perturbed = torch.clamp(sub_images + a * grad_sign, 0.0, 1.0)
            outputs = model(perturbed)
            sample_loss = loss_fn(outputs, sub_labels).item()
            if not math.isfinite(sample_loss):
                return {
                    "status": "ERROR", "alphas": [float(a) for a in alphas],
                    "losses": [], "slope": None, "details": "Non-finite loss in loss ray.",
                }
            losses.append(sample_loss)

    l0 = losses[0]
    l_end = losses[-1]
    slope = l_end - l0

    # If loss along gradient direction actually decreases or is completely flat despite non-trivial base loss
    if slope < -1e-4:
        status = "SUSPICIOUS"
        details = (
            f"Loss decreased along the gradient direction (delta = {slope:.4f}). "
            "The gradient vector does not point in a direction of increasing loss (shattered/misleading gradient)."
        )
    elif abs(slope) < 1e-6 and l0 > 0.05:
        status = "SUSPICIOUS"
        details = (
            f"Loss landscape is completely flat along the gradient ray (slope = {slope:.2e}). "
            "Vanishing gradient or local plateau detected."
        )
    else:
        status = "OK"
        details = (
            f"Endpoint loss change along the gradient direction: {slope:+.4f}. "
            "The endpoint check did not trigger a warning."
        )

    return {
        "status": status,
        "alphas": [float(a) for a in alphas],
        "losses": [float(l) for l in losses],
        "slope": float(slope),
        "details": details,
    }


def evaluate_pgd_restarts(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    clean_correct_mask: torch.Tensor,
    epsilon: float = 8 / 255,
    alpha: float = 2 / 255,
    steps: int = 10,
    restarts: int = 2,
    baseline_pgd_asr: Optional[float] = None,
    multi_label: bool = False,
    threshold: Union[float, torch.Tensor] = 0.68,
) -> Dict[str, Any]:
    """
    Evaluates PGD across independent random restarts.
    Reuses baseline_pgd_asr if supplied as Restart #1 to save compute.
    """
    eligible = int(clean_correct_mask.sum().item())
    if eligible == 0:
        return {
            "status": "NOT_AVAILABLE",
            "restart_success_rates": [],
            "spread_percentage_points": None,
            "details": "No clean-correct samples available to calculate ASR across restarts.",
        }

    rates = []
    if baseline_pgd_asr is not None:
        rates.append(baseline_pgd_asr)
        runs_needed = max(0, restarts - 1)
    else:
        runs_needed = restarts

    model.eval()
    for _ in range(runs_needed):
        adv = pgd_attack(
            model=model,
            images=images,
            labels=labels,
            epsilon=epsilon,
            alpha=alpha,
            steps=steps,
            random_start=True,
            multi_label=multi_label,
        )
        _require_finite(adv, "PGD restart images")
        with torch.no_grad():
            outputs = model(adv)
            _require_finite(outputs, "PGD restart outputs")
            if multi_label:
                thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(outputs.device)
                preds = (outputs.sigmoid() > thresh).long()
                adv_correct = (preds == labels.long()).all(dim=1)
            else:
                preds = outputs.argmax(dim=1)
                adv_correct = preds.eq(labels.long())

        fooled = clean_correct_mask & ~adv_correct
        asr = 100.0 * float(fooled.sum().item()) / eligible
        rates.append(round(asr, 2))

    spread = max(rates) - min(rates) if len(rates) > 1 else 0.0
    if len(rates) < 2:
        return {
            "status": "NOT_RUN",
            "restart_success_rates": rates,
            "spread_percentage_points": None,
            "details": "Restart sensitivity requires at least two independent attack runs.",
        }
    is_suspicious = spread >= 20.0

    if is_suspicious:
        status = "SUSPICIOUS"
        details = (
            f"High sensitivity to random restarts: spread of {spread:.2f} percentage points "
            f"across {len(rates)} restarts. Attack landscape may be shattered or rugged."
        )
    else:
        status = "OK"
        details = (
            f"Restart sensitivity is stable: spread is {spread:.2f} percentage points "
            f"across {len(rates)} restarts."
        )

    return {
        "status": status,
        "restart_success_rates": rates,
        "spread_percentage_points": round(spread, 2),
        "details": details,
    }


def evaluate_attack_strength_consistency(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    clean_correct_mask: torch.Tensor,
    epsilon: float = 8 / 255,
    alpha: float = 2 / 255,
    max_steps: int = 20,
    snapshot_steps: Optional[List[int]] = None,
    test_epsilons: Optional[List[float]] = None,
    loss_fn=None,
    multi_label: bool = False,
    threshold: Union[float, torch.Tensor] = 0.68,
) -> Dict[str, Any]:
    """
    Evaluates monotonicity with increasing optimization effort:
    1. Step Trajectory Snapshotting
    2. Epsilon Sweep
    """
    if loss_fn is None:
        if multi_label:
            loss_fn = lambda o, l: F.binary_cross_entropy_with_logits(o, l.float())
        else:
            loss_fn = lambda o, l: F.cross_entropy(o, l.long())

    if snapshot_steps is None:
        snapshot_steps = [5, 10, 20]
    if test_epsilons is None:
        test_epsilons = [0.5 * epsilon, 1.0 * epsilon, 2.0 * epsilon]

    eligible = int(clean_correct_mask.sum().item())
    if eligible == 0:
        return {
            "status": "NOT_AVAILABLE",
            "step_sweep": {"steps": snapshot_steps, "success_rates": []},
            "epsilon_sweep": {"epsilons": [round(e, 5) for e in test_epsilons], "success_rates": []},
            "non_monotonic_drops": [],
            "details": "No clean-correct samples available for strength consistency check.",
        }

    drops = []
    model.eval()

    # Step Trajectory Snapshotting (single run up to max_steps)
    step_rates = {}
    target_steps = sorted([s for s in snapshot_steps if s <= max_steps])
    if not target_steps:
        target_steps = [max_steps]

    orig_images = images.clone().detach()
    adv_images = orig_images + torch.empty_like(orig_images).uniform_(-epsilon, epsilon)
    adv_images = torch.clamp(adv_images, 0.0, 1.0)

    for step_idx in range(1, max_steps + 1):
        adv_images = adv_images.detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        outputs = model(adv_images)
        _require_finite(outputs, "step sweep outputs")
        loss = loss_fn(outputs, labels)
        grads = torch.autograd.grad(loss, adv_images, allow_unused=True)[0] if loss.requires_grad else None
        if grads is None:
            raise InputGradientUnavailableError("Input gradient unavailable during step sweep.")
        if not torch.isfinite(grads).all():
            raise ValueError("Non-finite input gradient during step sweep.")

        adv_images = adv_images.detach() + alpha * grads.sign()
        pert = torch.clamp(adv_images - orig_images, min=-epsilon, max=epsilon)
        adv_images = torch.clamp(orig_images + pert, 0.0, 1.0)

        if step_idx in target_steps:
            with torch.no_grad():
                step_out = model(adv_images)
                _require_finite(step_out, "step sweep outputs")
                if multi_label:
                    thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(step_out.device)
                    preds = (step_out.sigmoid() > thresh).long()
                    adv_correct = (preds == labels.long()).all(dim=1)
                else:
                    preds = step_out.argmax(dim=1)
                    adv_correct = preds.eq(labels.long())

            fooled = clean_correct_mask & ~adv_correct
            asr = 100.0 * float(fooled.sum().item()) / eligible
            step_rates[step_idx] = round(asr, 2)

    step_results = [step_rates[s] for s in target_steps]
    for i in range(1, len(step_results)):
        drop = step_results[i - 1] - step_results[i]
        if drop > 5.0:
            drops.append(
                f"Step drop: ASR fell by {drop:.1f}% when increasing PGD steps from "
                f"{target_steps[i - 1]} to {target_steps[i]}."
            )

    # Epsilon Sweep
    eps_results = []
    for eps_val in test_epsilons:
        adv_eps = pgd_attack(
            model=model,
            images=images,
            labels=labels,
            epsilon=eps_val,
            alpha=min(2 / 255, eps_val),
            steps=10,
            random_start=True,
            multi_label=multi_label,
        )
        _require_finite(adv_eps, "epsilon sweep images")
        with torch.no_grad():
            eps_out = model(adv_eps)
            _require_finite(eps_out, "epsilon sweep outputs")
            if multi_label:
                thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(eps_out.device)
                preds = (eps_out.sigmoid() > thresh).long()
                adv_correct = (preds == labels.long()).all(dim=1)
            else:
                preds = eps_out.argmax(dim=1)
                adv_correct = preds.eq(labels.long())

        fooled = clean_correct_mask & ~adv_correct
        asr = 100.0 * float(fooled.sum().item()) / eligible
        eps_results.append(round(asr, 2))

    for i in range(1, len(eps_results)):
        drop = eps_results[i - 1] - eps_results[i]
        if drop > 5.0:
            drops.append(
                f"Epsilon drop: ASR fell by {drop:.1f}% when increasing budget from "
                f"{test_epsilons[i - 1]:.4f} to {test_epsilons[i]:.4f}."
            )

    is_suspicious = len(drops) > 0
    if is_suspicious:
        status = "SUSPICIOUS"
        details = (
            f"Non-monotonic attack strength observed: {len(drops)} drop(s) detected. "
            "Final-iterate rates varied across these runs; this is a heuristic, not proof of masking."
        )
    else:
        status = "OK"
        details = "No drop greater than 5 percentage points was observed in the sampled step and epsilon sweeps."

    return {
        "status": status,
        "step_sweep": {
            "steps": target_steps,
            "success_rates": step_results,
        },
        "epsilon_sweep": {
            "epsilons": [round(float(e), 5) for e in test_epsilons],
            "success_rates": eps_results,
        },
        "non_monotonic_drops": drops,
        "details": details,
    }


def evaluate_fgsm_vs_pgd(
    fgsm_asr: float,
    pgd_asr: float,
    tolerance: float = 5.0,
) -> Dict[str, Any]:
    """
    Compares FGSM ASR against iterative PGD ASR.
    One-step attacks significantly outperforming iterative attacks is a classic masking signal.
    """
    diff = fgsm_asr - pgd_asr
    is_suspicious = diff > tolerance

    if is_suspicious:
        status = "SUSPICIOUS"
        details = (
            f"One-step FGSM outperformed iterative PGD by {diff:.2f} percentage points "
            f"(FGSM: {fgsm_asr:.2f}%, PGD: {pgd_asr:.2f}%). "
            "Iterative gradient descent failed to find better adversaries than single-step gradient."
        )
    elif diff >= 0:
        status = "OK"
        details = (
            f"FGSM ({fgsm_asr:.2f}%) exceeds PGD ({pgd_asr:.2f}%) by at most the {tolerance:.2f} pp tolerance."
        )
    else:
        status = "OK"
        details = f"Iterative PGD ({pgd_asr:.2f}%) matches or outperforms FGSM ({fgsm_asr:.2f}%)."

    return {
        "status": status,
        "fgsm_success_rate": round(fgsm_asr, 2),
        "pgd_success_rate": round(pgd_asr, 2),
        "delta": round(diff, 2),
        "details": details,
    }


def evaluate_random_search_baseline(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    clean_correct_mask: torch.Tensor,
    epsilon: float = 8 / 255,
    pgd_asr: float = 0.0,
    num_samples: int = 25,
    multi_label: bool = False,
    threshold: Union[float, torch.Tensor] = 0.68,
) -> Dict[str, Any]:
    """
    Lightweight Zero-Order (Gradient-Free) Random Perturbation Check.
    A random-noise advantage over PGD is a heuristic warning, not proof of masking.
    """
    eligible = int(clean_correct_mask.sum().item())
    if eligible == 0:
        return {
            "status": "NOT_AVAILABLE",
            "random_search_success_rate": None,
            "pgd_success_rate": round(pgd_asr, 2),
            "details": "No clean-correct samples available for random search.",
        }

    sub_images = images[clean_correct_mask]
    sub_labels = labels[clean_correct_mask]
    n_sub = sub_images.shape[0]

    model.eval()
    fooled_any = torch.zeros(n_sub, dtype=torch.bool, device=images.device)

    with torch.no_grad():
        for _ in range(num_samples):
            noise = torch.empty_like(sub_images).uniform_(-epsilon, epsilon)
            perturbed = torch.clamp(sub_images + noise, 0.0, 1.0)
            outputs = model(perturbed)
            _require_finite(outputs, "random-search outputs")
            if multi_label:
                thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(outputs.device)
                preds = (outputs.sigmoid() > thresh).long()
                fooled_any |= (preds != sub_labels.long()).any(dim=1)
            else:
                preds = outputs.argmax(dim=1)
                fooled_any |= (preds != sub_labels.long())

    random_asr = 100.0 * float(fooled_any.sum().item()) / eligible
    diff = random_asr - pgd_asr
    is_suspicious = diff > 5.0

    if is_suspicious:
        status = "SUSPICIOUS"
        details = (
            f"Gradient-free random noise achieved higher attack success ({random_asr:.2f}%) "
            f"than gradient-guided PGD ({pgd_asr:.2f}%). "
            "White-box gradients are less informative than random exploration."
        )
    else:
        status = "OK"
        details = (
            f"Random search ({random_asr:.2f}%) did not exceed PGD ({pgd_asr:.2f}%) "
            "by more than 5 percentage points."
        )

    return {
        "status": status,
        "random_search_success_rate": round(random_asr, 2),
        "pgd_success_rate": round(pgd_asr, 2),
        "details": details,
    }


def analyze_gradient_masking(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 8 / 255,
    alpha: float = 2 / 255,
    pgd_steps: int = 10,
    pgd_restarts: int = 2,
    run_random_search: bool = True,
    max_diagnostic_samples: int = 16,
    multi_label: bool = False,
    threshold: Union[float, torch.Tensor] = 0.68,
    fast_mode: bool = False,
    bpda_quantization_levels: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Master orchestrator evaluating heuristic indicators of gradient masking.
    Supports both single-label classification and multi-label open-vocabulary tagging (RAM++).
    """
    if images.shape[0] == 0 or labels.shape[0] != images.shape[0]:
        raise ValueError("Diagnostics require a non-empty image batch with one label per image.")
    if max_diagnostic_samples < 1 or pgd_steps < 1 or pgd_restarts < 1:
        raise ValueError("Diagnostic sample cap, PGD steps, and restarts must be positive.")
    if not math.isfinite(epsilon) or not math.isfinite(alpha) or epsilon <= 0 or alpha <= 0:
        raise ValueError("Epsilon and alpha must be finite and positive.")
    if not torch.isfinite(images).all() or (images < 0).any() or (images > 1).any():
        raise ValueError("Diagnostic images must be finite and in the [0, 1] pixel range.")
    if bpda_quantization_levels is not None and (
        bpda_quantization_levels < 2 or not hasattr(model, "base_model")
    ):
        raise ValueError("BPDA ray requires a quantized pipeline with a base model and at least two levels.")
    model.eval()
    device = images.device

    # Cap diagnostic sample size to guarantee interactive speed
    if images.shape[0] > max_diagnostic_samples:
        diag_images = images[:max_diagnostic_samples]
        diag_labels = labels[:max_diagnostic_samples]
    else:
        diag_images = images
        diag_labels = labels

    # 1. Clean accuracy and clean-correct mask
    with torch.no_grad():
        clean_outputs = model(diag_images)
        if not torch.isfinite(clean_outputs).all():
            raise ValueError("Model produced non-finite clean outputs during diagnostics.")
        if multi_label:
            thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(clean_outputs.device)
            clean_predictions = (clean_outputs.sigmoid() > thresh).long()
            clean_correct = (clean_predictions == diag_labels.long()).all(dim=1)
        else:
            clean_predictions = clean_outputs.argmax(dim=1)
            clean_correct = clean_predictions.eq(diag_labels.long())

    clean_correct_count = int(clean_correct.sum().item())
    total_samples = len(diag_labels)
    clean_accuracy = 100.0 * clean_correct_count / total_samples if total_samples > 0 else 0.0
    sig_grad = compute_gradient_health(model, diag_images, diag_labels, multi_label=multi_label)

    # Guard: Zero clean-correct edge case
    if clean_correct_count == 0:
        return {
            "status": "INCONCLUSIVE",
            "summary": (
                "Inconclusive: 0 evaluated samples were exactly correct on clean inputs. "
                "Attack success rate cannot be computed; input-gradient health is reported separately."
            ),
            "warning_reasons": ["No clean-correct samples available for diagnostic evaluation."],
            "actionable_guidance": [
                "Verify that annotations are exhaustive and match the RAM++ vocabulary, or evaluate a larger sample."
            ],
            "signals": {"gradient_health": sig_grad},
            "metadata": {
                "sample_count": total_samples,
                "clean_correct_count": 0,
                "clean_accuracy": 0.0,
                "epsilon": round(float(epsilon), 6),
                "pgd_steps": pgd_steps,
                "device": str(device),
                "multi_label": multi_label,
            },
            "limitations": [
                "Diagnostic requires at least one correctly classified clean image to compute Attack Success Rate (ASR).",
            ],
        }

    def unavailable_gradient_report(reason, gradient_health=None):
        if gradient_health is None:
            gradient_health = compute_gradient_health(model, diag_images, diag_labels, multi_label=multi_label)
        return {
            "status": "WARNING",
            "summary": "Input gradients are unavailable; gradient-based attack measurements could not be completed.",
            "warning_reasons": [str(reason), f"Gradient Health: {gradient_health['details']}"],
            "actionable_guidance": [
                "Check for non-differentiable preprocessing and consider BPDA or gradient-free attacks."
            ],
            "signals": {"gradient_health": gradient_health},
            "metadata": {
                "sample_count": total_samples,
                "clean_correct_count": clean_correct_count,
                "clean_accuracy": round(clean_accuracy, 2),
                "epsilon": round(float(epsilon), 6),
                "pgd_steps": pgd_steps,
                "device": str(device),
                "multi_label": multi_label,
            },
            "limitations": ["Incomplete gradient-based attack measurements are unavailable."],
        }

    if sig_grad["status"] == "ERROR":
        return {
            "status": "ERROR",
            "summary": "Input gradient health could not be established; attack measurements were not run.",
            "warning_reasons": [sig_grad["details"]],
            "actionable_guidance": ["Inspect the model and inputs for numerical or gradient errors."],
            "signals": {"gradient_health": sig_grad},
            "metadata": {
                "sample_count": total_samples, "clean_correct_count": clean_correct_count,
                "clean_accuracy": round(clean_accuracy, 2), "epsilon": float(epsilon),
                "pgd_steps": pgd_steps, "device": str(device), "multi_label": multi_label,
            },
            "limitations": ["Gradient-based attack measurements were not run."],
        }
    if sig_grad.get("input_disconnected"):
        return unavailable_gradient_report(sig_grad["details"], sig_grad)

    # Compute baselines on exactly the same samples and eligibility mask as the other signals.
    def attack_success_rate(adversarial_images):
        if not torch.isfinite(adversarial_images).all():
            raise ValueError("Attack produced non-finite images during diagnostics.")
        with torch.no_grad():
            outputs = model(adversarial_images)
            if not torch.isfinite(outputs).all():
                raise ValueError("Model produced non-finite attack outputs during diagnostics.")
            if multi_label:
                thresh = threshold if not isinstance(threshold, torch.Tensor) else threshold.to(outputs.device)
                correct = ((outputs.sigmoid() > thresh).long() == diag_labels.long()).all(dim=1)
            else:
                correct = outputs.argmax(dim=1).eq(diag_labels.long())
        return 100.0 * float((clean_correct & ~correct).sum().item()) / clean_correct_count

    try:
        adv_fgsm = fgsm_attack(model, diag_images, diag_labels, epsilon=epsilon, multi_label=multi_label)
        adv_pgd = pgd_attack(
            model=model, images=diag_images, labels=diag_labels, epsilon=epsilon,
            alpha=alpha, steps=pgd_steps, random_start=True, multi_label=multi_label,
        )
    except InputGradientUnavailableError as exc:
        return unavailable_gradient_report(exc)
    baseline_fgsm_asr = attack_success_rate(adv_fgsm)
    baseline_pgd_asr = attack_success_rate(adv_pgd)

    # Signal 2: 1D Loss Landscape Ray
    sig_ray = evaluate_loss_landscape_ray(
        model=model,
        images=diag_images,
        labels=diag_labels,
        clean_correct_mask=clean_correct,
        epsilon=epsilon,
        multi_label=multi_label,
    )

    # Compute BPDA loss ray for direct side-by-side comparison graph
    bpda_ray = {"status": "NOT_RUN", "losses": [], "details": "BPDA ray was not requested."}
    if bpda_quantization_levels is not None:
        try:
            from attacks.bpda_pgd import straight_through_quantize
            sub_imgs = diag_images[clean_correct]
            sub_lbls = diag_labels[clean_correct]
            x_b = sub_imgs.clone().detach().requires_grad_(True)
            x_bq = straight_through_quantize(x_b, bpda_quantization_levels)
            out_b = model.base_model(x_bq)
            loss_b = (F.binary_cross_entropy_with_logits(out_b, sub_lbls.float())
                      if multi_label else F.cross_entropy(out_b, sub_lbls.long()))
            b_grad = torch.autograd.grad(loss_b, x_b, allow_unused=True)[0] if loss_b.requires_grad else None
            if b_grad is None or not torch.isfinite(b_grad).all():
                raise ValueError("BPDA input gradient is unavailable or non-finite.")
            b_sign = b_grad.sign()
            with torch.no_grad():
                for a in sig_ray.get("alphas", []):
                    p_img = torch.clamp(sub_imgs + a * b_sign, 0.0, 1.0)
                    p_out = model(p_img)
                    loss = (F.binary_cross_entropy_with_logits(p_out, sub_lbls.float())
                            if multi_label else F.cross_entropy(p_out, sub_lbls.long()))
                    value = loss.item()
                    if not math.isfinite(value):
                        raise ValueError("Non-finite BPDA ray loss.")
                    bpda_ray["losses"].append(float(value))
            bpda_ray.update(status="OK", details="BPDA loss ray measured.")
        except Exception as exc:
            bpda_ray.update(status="ERROR", losses=[], details=f"BPDA loss ray failed: {exc}")
    sig_ray["bpda_losses"] = bpda_ray["losses"]
    sig_ray["bpda_status"] = bpda_ray["status"]
    sig_ray["bpda_details"] = bpda_ray["details"]

    # Signal 3: PGD Restart Sensitivity
    try:
        sig_restarts = evaluate_pgd_restarts(
            model=model,
            images=diag_images,
            labels=diag_labels,
            clean_correct_mask=clean_correct,
            epsilon=epsilon,
            alpha=alpha,
            steps=pgd_steps,
            restarts=1 if fast_mode else pgd_restarts,
            baseline_pgd_asr=baseline_pgd_asr,
            multi_label=multi_label,
            threshold=threshold,
        )
    except InputGradientUnavailableError as exc:
        return unavailable_gradient_report(exc, sig_grad)

    # Signal 4: Attack Strength Consistency
    if fast_mode:
        sig_strength = {
            "status": "NOT_RUN",
            "step_sweep": {"steps": [], "success_rates": []},
            "epsilon_sweep": {"epsilons": [], "success_rates": []},
            "non_monotonic_drops": [],
            "details": "Attack strength sweeps were not run in fast mode.",
        }
    else:
        try:
            sig_strength = evaluate_attack_strength_consistency(
                model=model,
                images=diag_images,
                labels=diag_labels,
                clean_correct_mask=clean_correct,
                epsilon=epsilon,
                alpha=alpha,
                max_steps=max(20, pgd_steps),
                multi_label=multi_label,
                threshold=threshold,
            )
        except InputGradientUnavailableError as exc:
            return unavailable_gradient_report(exc, sig_grad)

    # Signal 5: FGSM vs PGD Discrepancy
    sig_fgsm_pgd = evaluate_fgsm_vs_pgd(
        fgsm_asr=baseline_fgsm_asr,
        pgd_asr=baseline_pgd_asr,
    )

    # Signal 6: Random Search Baseline
    if run_random_search:
        sig_rand = evaluate_random_search_baseline(
            model=model,
            images=diag_images,
            labels=diag_labels,
            clean_correct_mask=clean_correct,
            epsilon=epsilon,
            pgd_asr=baseline_pgd_asr,
            multi_label=multi_label,
            threshold=threshold,
        )
    else:
        sig_rand = {
            "status": "NOT_RUN",
            "random_search_success_rate": None,
            "pgd_success_rate": round(baseline_pgd_asr, 2),
            "details": "Random search baseline was disabled by configuration.",
        }

    signals = {
        "gradient_health": sig_grad,
        "loss_landscape_ray": sig_ray,
        "pgd_restart_sensitivity": sig_restarts,
        "attack_strength_consistency": sig_strength,
        "fgsm_vs_pgd": sig_fgsm_pgd,
        "gradient_free_baseline": sig_rand,
    }

    # Aggregate warnings and guidance
    warning_reasons = []
    actionable_guidance = []

    if sig_grad["status"] in ("SUSPICIOUS", "ERROR"):
        warning_reasons.append(f"Gradient Health: {sig_grad['details']}")
        actionable_guidance.append(
            "Gradients are near-zero or disconnected. If using non-differentiable preprocessing, "
            "apply BPDA (Backward Pass Differentiable Approximation)."
        )

    if sig_ray["status"] in ("SUSPICIOUS", "ERROR"):
        warning_reasons.append(f"Loss Landscape: {sig_ray['details']}")
        actionable_guidance.append(
            "Inspect the loss-ray measurement and consider adaptive step sizes or gradient-free evaluation."
        )

    if sig_restarts["status"] == "SUSPICIOUS":
        warning_reasons.append(f"PGD Restarts: {sig_restarts['details']}")
        actionable_guidance.append(
            "High variance across random restarts suggests local minima traps. Increase random restart count (e.g. 10-20 restarts)."
        )

    if sig_strength["status"] == "SUSPICIOUS":
        warning_reasons.append(f"Attack Strength: {sig_strength['details']}")
        actionable_guidance.append(
            "Attack success drops as perturbation effort grows. Check optimizer step size decay or boundary clamping issues."
        )

    if sig_fgsm_pgd["status"] == "SUSPICIOUS":
        warning_reasons.append(f"FGSM vs PGD: {sig_fgsm_pgd['details']}")
        actionable_guidance.append(
            "One-step attack outperformed iterative attack. Review PGD step size (alpha) and investigate potential shattered gradients."
        )

    if sig_rand["status"] == "SUSPICIOUS":
        warning_reasons.append(f"Random Exploration: {sig_rand['details']}")
        actionable_guidance.append(
            "Pure random perturbations outperformed gradient descent. Perform robust evaluation using decision-based attacks (e.g., Square Attack or RayS)."
        )

    if sig_ray["bpda_status"] == "ERROR":
        warning_reasons.append(f"BPDA Loss Ray: {sig_ray['bpda_details']}")

    # Determine overall status
    if any(s.get("status") == "ERROR" for s in signals.values()) or sig_ray["bpda_status"] == "ERROR":
        status = "WARNING"
        summary = (
            f"Potential gradient masking or numerical instability: {len(warning_reasons)} warning(s) flagged. "
            "Gradient-based evaluations may not provide an accurate assessment of model robustness."
        )
    elif len(warning_reasons) > 0:
        status = "WARNING"
        summary = (
            f"Potential gradient masking: {len(warning_reasons)} suspicious signal(s) observed. "
            "The evaluated gradient-based attacks may be underestimating the model's true vulnerability."
        )
    elif any(s.get("status") in ("NOT_RUN", "NOT_AVAILABLE") for s in signals.values()):
        status = "INCONCLUSIVE"
        summary = "No warning was detected in the completed checks, but some diagnostics were not run or unavailable."
    else:
        status = "NO_STRONG_SIGNAL"
        summary = (
            "No strong gradient-masking signal detected across the evaluated diagnostics. "
            "This does not prove the model is robust or that masking is entirely absent."
        )

    return {
        "status": status,
        "summary": summary,
        "warning_reasons": warning_reasons,
        "actionable_guidance": list(dict.fromkeys(actionable_guidance)),
        "signals": signals,
        "metadata": {
            "sample_count": total_samples,
            "clean_correct_count": clean_correct_count,
            "clean_accuracy": round(clean_accuracy, 2),
            "epsilon": round(float(epsilon), 6),
            "pgd_steps": pgd_steps,
            "pgd_restarts": 1 if fast_mode else pgd_restarts,
            "alpha": float(alpha),
            "pgd_random_start": True,
            "fgsm_success_rate": round(baseline_fgsm_asr, 2),
            "pgd_success_rate": round(baseline_pgd_asr, 2),
            "device": str(device),
            "multi_label": multi_label,
        },
        "limitations": [
            "This is a heuristic diagnostic and does not prove the presence or absence of gradient masking.",
            "Results apply strictly to the evaluated sample batch, threat model (Linf), and attack configurations.",
            "Gradient magnitude heuristics depend on the loss scale and model output dimensions.",
            "Small sample sets and independent random starts can produce noisy attack-rate comparisons.",
            "The loss ray extends to 1.5 times epsilon for visualization; points beyond epsilon are outside the attack budget.",
        ],
    }
