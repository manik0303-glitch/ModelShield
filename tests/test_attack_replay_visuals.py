import numpy as np
import pytest
import torch

from ui.attack_replay import perturbation_heatmap, replay_charts


def test_heatmap_distinguishes_zero_from_small_changes():
    original = torch.zeros(3, 2, 2)
    heatmap, maximum = perturbation_heatmap(original, original, 0.1)
    assert heatmap is None
    assert maximum == 0

    changed = original.clone()
    changed[1, 0, 0] = 1e-8
    heatmap, maximum = perturbation_heatmap(changed, original, 0.1)
    assert heatmap is not None
    assert maximum > 0


def test_heatmap_uses_shared_budget_scale_and_max_rgb_difference():
    original = torch.zeros(3, 1, 3)
    changed = original.clone()
    changed[0, 0, 0] = 0.05
    changed[1, 0, 1] = 0.05
    changed[2, 0, 2] = 0.2
    heatmap, maximum = perturbation_heatmap(changed, original, 0.1)
    assert maximum == pytest.approx(0.2)
    assert np.array_equal(heatmap[0, 0], heatmap[0, 1])
    assert not np.array_equal(heatmap[0, 1], heatmap[0, 2])

    at_budget = original.clone()
    at_budget[0, 0, 2] = 0.1
    at_budget_map, _ = perturbation_heatmap(at_budget, original, 0.1)
    assert np.array_equal(heatmap[0, 2], at_budget_map[0, 2])


def test_charts_use_recorded_steps_and_leave_final_gradient_unmeasured():
    original = torch.zeros(1, 1, 1)

    def frame(step, value, gradient):
        return {
            "step": step,
            "images": torch.full((1, 1, 1, 1), value),
            "gradient_norms": [gradient] if gradient is not None else None,
        }

    replay = {
        "pgd": [frame(0, 0, 0), frame(1, 0, 0), frame(2, 0, None)],
        "bpda": [frame(0, 0, 0.2), frame(1, 0.03, 0.1), frame(2, 0.05, None)],
    }
    gradients, deviations = replay_charts(replay, original, 0, 0.1, 1)
    assert list(gradients.data[0].y) == [0, 0, None]
    assert list(gradients.data[1].y) == [0.2, 0.1, None]
    assert list(deviations.data[0].y) == [0, 0, 0]
    assert list(deviations.data[1].y) == pytest.approx([0, 0.03, 0.05])
    assert deviations.layout.shapes[0].y0 == 0.1
    assert gradients.layout.shapes[-1].x0 == 1
