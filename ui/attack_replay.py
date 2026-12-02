import math

import numpy as np
import plotly.graph_objects as go
from matplotlib import colormaps


REPLAY_COLORMAP = colormaps["inferno"]


def perturbation_heatmap(image, original, epsilon):
    """Map the per-pixel maximum channel deviation to a fixed [0, epsilon] scale."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("The perturbation budget must be finite and positive.")
    deviation = (image - original).abs().amax(dim=0).cpu().numpy()
    maximum = float(np.max(deviation))
    if not np.isfinite(deviation).all() or maximum == 0:
        return None, maximum
    scaled = np.clip(deviation / epsilon, 0, 1)
    return (REPLAY_COLORMAP(scaled)[..., :3] * 255).astype(np.uint8), maximum


def replay_charts(replay, original, sample_index, epsilon, selected_step):
    """Build plots directly from the recorded images and gradients."""
    gradients = go.Figure()
    deviations = go.Figure()
    for attack, title, color in (
        ("pgd", "Standard PGD", "#5cc8d7"),
        ("bpda", "BPDA PGD", "#e8a33d"),
    ):
        frames = replay[attack]
        steps = [frame["step"] for frame in frames]
        norms = [
            frame["gradient_norms"][sample_index] if frame["gradient_norms"] is not None else None
            for frame in frames
        ]
        maximums = [
            float((frame["images"][sample_index] - original).abs().max().item())
            for frame in frames
        ]
        gradients.add_trace(go.Scatter(
            x=steps, y=norms, name=title, mode="lines+markers",
            line={"color": color}, connectgaps=False,
        ))
        deviations.add_trace(go.Scatter(
            x=steps, y=maximums, name=title, mode="lines+markers", line={"color": color},
        ))

    deviations.add_hline(y=epsilon, line_dash="dash", line_color="#ff5c5c")
    for fig, title, y_title in (
        (gradients, "Gradient strength", "Gradient L2"),
        (deviations, "Perturbation vs budget", "L-infinity deviation"),
    ):
        fig.add_vline(x=selected_step, line_dash="dot", line_color="#8394a1")
        fig.update_layout(
            title=title, height=280,
            margin=dict(l=20, r=20, t=55, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_xaxes(title_text="Attack step", dtick=1)
        fig.update_yaxes(title_text=y_title, rangemode="tozero", tickformat=".1e")
    return gradients, deviations
