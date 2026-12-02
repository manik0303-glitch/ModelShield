"""Core runtime monitor: event store, drift statistics, threshold alerts, incident hand-off.

Pure Python + NumPy. No Streamlit or PyTorch imports, so it is unit-testable offline.
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Set

import numpy as np

DRIFT_DISCLAIMER = (
    "Drift and operational anomalies have many benign causes (new traffic mix, "
    "client changes, deployments). This alert is a signal to triage, not proof of an attack."
)

_SEVERITY_ORDER = {"info": 0, "medium": 1, "high": 2, "critical": 3}


@dataclass
class MonitorConfig:
    # Baseline / comparison windows (counted in successful requests)
    baseline_size: int = 50
    window_size: int = 50
    min_window_for_drift: int = 20

    # Operational thresholds
    latency_p95_ms: float = 5000.0
    error_rate: float = 0.05
    min_events_for_error_rate: int = 20
    availability_gap_s: float = 300.0
    volume_window_s: float = 60.0
    volume_high_ratio: float = 3.0
    volume_low_ratio: float = 0.25

    # Behavioural / input drift thresholds
    tag_jsd: float = 0.35          # Jensen-Shannon divergence (base 2, range 0..1)
    tag_count_z: float = 3.0       # shift in mean number of tags per image
    input_shift_z: float = 3.0     # shift in mean pixel level / contrast

    # Alert handling
    alert_cooldown_s: float = 300.0
    forward_severities: Set[str] = field(default_factory=lambda: {"high", "critical"})

    # Storage
    log_dir: Path = Path(__file__).resolve().parents[1] / "results" / "monitoring"
    max_events: int = 5000
    persist: bool = True
    allow_demo_events: bool = False


@dataclass
class Event:
    ts: float
    latency_ms: float
    ok: bool
    tags: List[str] = field(default_factory=list)
    mean_conf: Optional[float] = None
    input_mean: Optional[float] = None
    input_std: Optional[float] = None
    error: Optional[str] = None
    source: str = "live"           # "live" or "demo"


def _jsd(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Jensen-Shannon divergence (base 2) between two sparse distributions."""
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    pv = np.array([p.get(k, 0.0) for k in keys], dtype=float)
    qv = np.array([q.get(k, 0.0) for k in keys], dtype=float)
    pv, qv = pv / pv.sum(), qv / qv.sum()
    m = 0.5 * (pv + qv)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return max(0.0, min(1.0, 0.5 * kl(pv, m) + 0.5 * kl(qv, m)))


def _tag_distribution(events: Sequence[Event]) -> Dict[str, float]:
    counts: Counter = Counter()
    for e in events:
        counts.update(set(e.tags))
    total = sum(counts.values())
    return {t: c / total for t, c in counts.items()} if total else {}


def _z_shift(base: np.ndarray, recent: np.ndarray, sd_floor: float) -> Optional[float]:
    if len(base) < 2 or len(recent) < 1:
        return None
    sd = max(float(np.std(base, ddof=1)), sd_floor)
    se = sd / math.sqrt(len(recent))
    return float((np.mean(recent) - np.mean(base)) / se)


class RuntimeMonitor:
    def __init__(self, config: Optional[MonitorConfig] = None):
        self.config = config or MonitorConfig()
        self._lock = threading.RLock()
        self._events: Deque[Event] = deque(maxlen=self.config.max_events)
        self._alerts: List[dict] = []
        self._last_alert_ts: Dict[str, float] = {}
        self._baseline: Optional[List[Event]] = None
        self._baseline_locked = False
        self._load()

    # ------------------------------------------------------------------ storage
    @property
    def _events_path(self) -> Path:
        return Path(self.config.log_dir) / "events.jsonl"

    @property
    def _alerts_path(self) -> Path:
        return Path(self.config.log_dir) / "alerts.jsonl"

    @property
    def incident_queue_path(self) -> Path:
        return Path(self.config.log_dir) / "incident_queue.jsonl"

    def _append(self, path: Path, obj: dict) -> None:
        if not self.config.persist:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(obj) + "\n")
        except OSError:
            pass  # monitoring must never break inference

    def _load(self) -> None:
        if not self.config.persist:
            return
        for path, sink in ((self._events_path, "events"), (self._alerts_path, "alerts")):
            if not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()[-self.config.max_events:]
                for line in lines:
                    obj = json.loads(line)
                    if sink == "events":
                        event = Event(**obj)
                        if event.source != "demo" or self.config.allow_demo_events:
                            self._events.append(event)
                    elif obj.get("traffic_scope") == "live":
                        self._alerts.append(obj)
            except (OSError, ValueError, TypeError):
                continue
        for a in self._alerts:
            self._last_alert_ts[a["kind"]] = max(self._last_alert_ts.get(a["kind"], 0.0), a["ts"])
        self._try_lock_baseline()

    # ------------------------------------------------------------------ ingest
    def record(
        self,
        latency_ms: float,
        tags: Optional[Sequence[str]] = None,
        mean_conf: Optional[float] = None,
        input_mean: Optional[float] = None,
        input_std: Optional[float] = None,
        ts: Optional[float] = None,
        source: str = "live",
    ) -> List[dict]:
        ev = Event(
            ts=ts if ts is not None else time.time(),
            latency_ms=float(latency_ms),
            ok=True,
            tags=list(tags or []),
            mean_conf=mean_conf,
            input_mean=input_mean,
            input_std=input_std,
            source=source,
        )
        return self._ingest(ev)

    def record_error(self, error: str, latency_ms: float = 0.0, ts: Optional[float] = None,
                     source: str = "live") -> List[dict]:
        ev = Event(ts=ts if ts is not None else time.time(), latency_ms=float(latency_ms),
                   ok=False, error=str(error)[:300], source=source)
        return self._ingest(ev)

    def _ingest(self, ev: Event) -> List[dict]:
        if ev.source == "demo" and not self.config.allow_demo_events:
            raise ValueError("Demo events require a separate demo monitor.")
        with self._lock:
            self._events.append(ev)
            self._append(self._events_path, asdict(ev))
            self._try_lock_baseline()
            return self.evaluate(now=ev.ts)

    # ------------------------------------------------------------------ baseline
    def _ok_events(self) -> List[Event]:
        return [e for e in self._events if e.ok]

    def _try_lock_baseline(self) -> None:
        if self._baseline_locked:
            return
        ok = self._ok_events()
        if len(ok) >= self.config.baseline_size:
            self._baseline = ok[: self.config.baseline_size]
            self._baseline_locked = True

    def reset_baseline(self) -> None:
        """Re-learn the baseline from the next `baseline_size` successful requests."""
        with self._lock:
            self._baseline, self._baseline_locked = None, False
            # Drop history so the new baseline is built from fresh traffic only.
            self._events.clear()

    def baseline_progress(self) -> tuple:
        with self._lock:
            n = self.config.baseline_size if self._baseline_locked else min(
                len(self._ok_events()), self.config.baseline_size)
            return n, self.config.baseline_size

    def recent_window(self) -> List[Event]:
        with self._lock:
            ok = self._ok_events()
            skip = self.config.baseline_size if self._baseline_locked else len(ok)
            return ok[skip:][-self.config.window_size:]

    # ------------------------------------------------------------------ metrics
    def operational_metrics(self, now: Optional[float] = None) -> dict:
        now = now if now is not None else time.time()
        with self._lock:
            evs = list(self._events)
        recent = evs[-max(self.config.window_size, 1):]
        lat = np.array([e.latency_ms for e in recent if e.ok], dtype=float)
        errs = sum(1 for e in recent if not e.ok)
        in_window = [e for e in evs if now - e.ts <= self.config.volume_window_s]
        return {
            "total_requests": len(evs),
            "recent_requests": len(recent),
            "latency_p50_ms": float(np.percentile(lat, 50)) if lat.size else None,
            "latency_p95_ms": float(np.percentile(lat, 95)) if lat.size else None,
            "error_rate": (errs / len(recent)) if recent else None,
            "requests_last_window": len(in_window),
            "seconds_since_last_request": (now - evs[-1].ts) if evs else None,
        }

    def drift_metrics(self) -> dict:
        with self._lock:
            base, recent = self._baseline, self.recent_window()
        out = {"baseline_ready": base is not None, "recent_count": len(recent),
               "tag_jsd": None, "tag_count_z": None, "input_mean_z": None, "input_std_z": None,
               "top_tag_shift": []}
        if base is None or len(recent) < self.config.min_window_for_drift:
            return out
        pb, pr = _tag_distribution(base), _tag_distribution(recent)
        if pb and pr:
            out["tag_jsd"] = _jsd(pb, pr)
            shifts = sorted(((t, pr.get(t, 0.0) - pb.get(t, 0.0)) for t in set(pb) | set(pr)),
                            key=lambda x: abs(x[1]), reverse=True)[:10]
            out["top_tag_shift"] = [{"tag": t, "baseline": pb.get(t, 0.0), "recent": pr.get(t, 0.0)}
                                    for t, _ in shifts]
        out["tag_count_z"] = _z_shift(np.array([len(e.tags) for e in base], float),
                                      np.array([len(e.tags) for e in recent], float), sd_floor=0.5)
        for key, name in (("input_mean", "input_mean_z"), ("input_std", "input_std_z")):
            b = np.array([getattr(e, key) for e in base if getattr(e, key) is not None], float)
            r = np.array([getattr(e, key) for e in recent if getattr(e, key) is not None], float)
            out[name] = _z_shift(b, r, sd_floor=0.02)
        return out

    # ------------------------------------------------------------------ alerting
    def evaluate(self, now: Optional[float] = None) -> List[dict]:
        """Check all thresholds; return alerts newly raised by this call."""
        cfg, now = self.config, (now if now is not None else time.time())
        op, dr = self.operational_metrics(now), self.drift_metrics()
        candidates = []

        if op["latency_p95_ms"] is not None and op["latency_p95_ms"] > cfg.latency_p95_ms:
            candidates.append(("latency_p95", "medium", op["latency_p95_ms"], cfg.latency_p95_ms,
                               f"p95 latency {op['latency_p95_ms']:.0f} ms exceeds {cfg.latency_p95_ms:.0f} ms."))
        if op["error_rate"] is not None and op["recent_requests"] >= cfg.min_events_for_error_rate \
                and op["error_rate"] > cfg.error_rate:
            sev = "critical" if op["error_rate"] > 0.5 else "high"
            candidates.append(("error_rate", sev, op["error_rate"], cfg.error_rate,
                               f"Error rate {op['error_rate']:.1%} exceeds {cfg.error_rate:.1%}."))
        gap = op["seconds_since_last_request"]
        if gap is not None and gap > cfg.availability_gap_s:
            candidates.append(("availability_gap", "medium", gap, cfg.availability_gap_s,
                               f"No requests for {gap:.0f} s (threshold {cfg.availability_gap_s:.0f} s)."))
        self._volume_candidates(op, now, candidates)

        if dr["tag_jsd"] is not None and dr["tag_jsd"] > cfg.tag_jsd:
            sev = "high" if dr["tag_jsd"] > 0.6 else "medium"
            candidates.append(("tag_distribution_drift", sev, dr["tag_jsd"], cfg.tag_jsd,
                               f"Predicted-tag distribution diverged from baseline (JSD {dr['tag_jsd']:.2f})."))
        if dr["tag_count_z"] is not None and abs(dr["tag_count_z"]) > cfg.tag_count_z:
            candidates.append(("tag_count_shift", "medium", dr["tag_count_z"], cfg.tag_count_z,
                               f"Mean tags per image shifted (z={dr['tag_count_z']:+.1f})."))
        for key, label in (("input_mean_z", "mean pixel level"), ("input_std_z", "image contrast")):
            if dr[key] is not None and abs(dr[key]) > cfg.input_shift_z:
                candidates.append((f"input_shift_{key[6:-2]}", "medium", dr[key], cfg.input_shift_z,
                                   f"Input {label} shifted vs reference (z={dr[key]:+.1f})."))

        raised = []
        with self._lock:
            for kind, sev, value, thr, msg in candidates:
                if now - self._last_alert_ts.get(kind, -1e18) < cfg.alert_cooldown_s:
                    continue
                self._last_alert_ts[kind] = now
                alert = {"id": uuid.uuid4().hex[:10], "ts": now, "kind": kind, "severity": sev,
                         "message": msg, "value": float(value), "threshold": float(thr),
                         "note": DRIFT_DISCLAIMER, "forwarded": False,
                         "traffic_scope": "demo" if cfg.allow_demo_events else "live"}
                if sev in cfg.forward_severities:
                    self._forward(alert)
                self._alerts.append(alert)
                self._append(self._alerts_path, alert)
                raised.append(alert)
        return raised

    def _volume_candidates(self, op: dict, now: float, out: list) -> None:
        cfg = self.config
        with self._lock:
            base = self._baseline
        if not base or len(base) < 2:
            return
        span = base[-1].ts - base[0].ts
        if span < 1.0:
            return
        base_rate = (len(base) - 1) / span * cfg.volume_window_s
        cur = op["requests_last_window"]
        if base_rate > 0 and cur / base_rate > cfg.volume_high_ratio:
            out.append(("volume_spike", "medium", cur / base_rate, cfg.volume_high_ratio,
                        f"Request volume is {cur / base_rate:.1f}x the baseline rate."))
        elif base_rate >= 4 and 0 < cur and cur / base_rate < cfg.volume_low_ratio:
            out.append(("volume_drop", "medium", cur / base_rate, cfg.volume_low_ratio,
                        f"Request volume fell to {cur / base_rate:.0%} of the baseline rate."))

    def _forward(self, alert: dict) -> None:
        """Hand an alert to Incident Response triage (JSONL queue; swap for an API call if needed)."""
        ticket = {
            "alert_id": alert["id"], "ts": alert["ts"], "source": "runtime_monitoring",
            "kind": alert["kind"], "severity": alert["severity"], "summary": alert["message"],
            "evidence": {"value": alert["value"], "threshold": alert["threshold"]},
            "status": "needs_triage",
            "guidance": DRIFT_DISCLAIMER,
        }
        self._append(self.incident_queue_path, ticket)
        alert["forwarded"] = True

    # ------------------------------------------------------------------ views
    def alerts(self, min_severity: str = "info") -> List[dict]:
        floor = _SEVERITY_ORDER.get(min_severity, 0)
        with self._lock:
            return [a for a in reversed(self._alerts) if _SEVERITY_ORDER.get(a["severity"], 0) >= floor]

    def events(self) -> List[Event]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._alerts.clear()
            self._last_alert_ts.clear()
            self._baseline, self._baseline_locked = None, False
            if self.config.persist:
                for p in (self._events_path, self._alerts_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def snapshot(self) -> dict:
        return {"operational": self.operational_metrics(), "drift": self.drift_metrics(),
                "baseline_progress": self.baseline_progress(), "alert_count": len(self._alerts)}


_MONITOR: Optional[RuntimeMonitor] = None
_MONITOR_LOCK = threading.Lock()


def get_monitor() -> RuntimeMonitor:
    """Process-wide singleton (survives Streamlit reruns)."""
    global _MONITOR
    with _MONITOR_LOCK:
        if _MONITOR is None:
            _MONITOR = RuntimeMonitor()
        return _MONITOR
