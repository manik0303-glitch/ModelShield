"""Thin wrapper that records runtime telemetry around an existing RAM++ prediction call."""
from __future__ import annotations

import time
from typing import Callable, Optional, Sequence

from monitoring.monitor import RuntimeMonitor, get_monitor


def monitored_predict(
    model,
    image_tensor,
    threshold,
    device,
    tag_list: Sequence[str],
    monitor: Optional[RuntimeMonitor] = None,
    predict_fn: Optional[Callable] = None,
    source: str = "live",
):
    """Drop-in replacement for `predict_multilabel(model, tensor, threshold=..., device=...)`.

    Returns the same `(logits, pred_binary)` tuple. Telemetry failures never affect inference;
    model errors are recorded and re-raised unchanged.
    """
    if predict_fn is None:
        from evaluation.prediction_utils import predict_multilabel as predict_fn  # lazy: keeps torch optional
    monitor = monitor or get_monitor()

    start = time.perf_counter()
    try:
        logits, pred_binary = predict_fn(model, image_tensor, threshold=threshold, device=device)
    except Exception as exc:
        try:
            monitor.record_error(f"{type(exc).__name__}: {exc}",
                                 latency_ms=(time.perf_counter() - start) * 1000, source=source)
        except Exception:
            pass
        raise
    latency_ms = (time.perf_counter() - start) * 1000

    try:
        idx = (pred_binary[0] == 1).nonzero(as_tuple=True)[0].cpu().tolist()
        tags = [tag_list[i] for i in idx]
        probs = logits.detach().sigmoid()[0].cpu()
        mean_conf = float(probs[idx].mean()) if idx else None
        x = image_tensor.detach().float()
        monitor.record(
            latency_ms=latency_ms, tags=tags, mean_conf=mean_conf,
            input_mean=float(x.mean()), input_std=float(x.std()), source=source,
        )
    except Exception:
        pass
    return logits, pred_binary
