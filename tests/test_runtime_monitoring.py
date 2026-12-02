import json
import random
from pathlib import Path

import pytest
import torch

from monitoring.instrument import monitored_predict
from monitoring.monitor import DRIFT_DISCLAIMER, MonitorConfig, RuntimeMonitor, _jsd

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
BASE_TAGS = ["dog", "grass", "park", "tree", "sky", "person"]


def make_monitor(tmp_path=None, **overrides):
    cfg = MonitorConfig(
        baseline_size=30, window_size=30, min_window_for_drift=20,
        persist=tmp_path is not None, log_dir=(tmp_path or Path(".")) / "mon",
        alert_cooldown_s=0, **overrides,
    )
    return RuntimeMonitor(cfg)


def feed(mon, n, start_ts, tags_pool, latency=500.0, bright=0.45, seed=1):
    rng = random.Random(seed)
    alerts = []
    for i in range(n):
        alerts += mon.record(
            latency_ms=rng.gauss(latency, 20), tags=rng.sample(tags_pool, rng.randint(3, 4)),
            input_mean=rng.gauss(bright, 0.02), input_std=rng.gauss(0.25, 0.02),
            ts=start_ts + i * 2.0,
        )
    return alerts


def test_jsd_bounds():
    assert _jsd({"a": 1.0}, {"a": 1.0}) == pytest.approx(0.0)
    assert _jsd({"a": 1.0}, {"b": 1.0}) == pytest.approx(1.0)


def test_stable_traffic_raises_no_drift_alerts():
    mon = make_monitor()
    alerts = feed(mon, 60, 1000.0, BASE_TAGS, seed=1)
    assert not [a for a in alerts if a["kind"] in {"tag_distribution_drift", "tag_count_shift"}
                or a["kind"].startswith("input_shift")]


def test_tag_and_input_drift_detected_and_high_severity_forwarded(tmp_path):
    mon = make_monitor(tmp_path)
    feed(mon, 30, 1000.0, BASE_TAGS, seed=1)
    alerts = feed(mon, 30, 1100.0, ["night", "neon", "city", "street", "light"], bright=0.10, seed=2)
    kinds = {a["kind"] for a in alerts}
    assert "tag_distribution_drift" in kinds
    assert "input_shift_mean" in kinds
    drift = next(a for a in alerts if a["kind"] == "tag_distribution_drift")
    assert drift["severity"] == "high" and drift["forwarded"] is True
    assert drift["note"] == DRIFT_DISCLAIMER

    queue = (tmp_path / "mon" / "incident_queue.jsonl").read_text().splitlines()
    ticket = json.loads(queue[0])
    assert ticket["status"] == "needs_triage" and "not proof of an attack" in ticket["guidance"]
    # medium-severity alerts are not forwarded
    assert all(a["forwarded"] is False for a in alerts if a["severity"] == "medium")


def test_latency_and_error_rate_alerts():
    mon = make_monitor(latency_p95_ms=1000.0, min_events_for_error_rate=10)
    feed(mon, 5, 1000.0, BASE_TAGS, latency=3000.0)
    assert any(a["kind"] == "latency_p95" for a in mon.alerts())
    mon2 = make_monitor(min_events_for_error_rate=10)
    for i in range(12):
        mon2.record_error("boom", ts=1000.0 + i)
    err = [a for a in mon2.alerts() if a["kind"] == "error_rate"]
    assert err and err[0]["severity"] == "critical" and err[0]["forwarded"]


def test_availability_gap_alert():
    mon = make_monitor(availability_gap_s=60.0)
    mon.record(latency_ms=100.0, tags=["a"], ts=1000.0)
    raised = mon.evaluate(now=1200.0)
    assert [a["kind"] for a in raised] == ["availability_gap"]


def test_cooldown_suppresses_repeat_alerts():
    cfg = MonitorConfig(persist=False, alert_cooldown_s=300.0, latency_p95_ms=10.0)
    mon = RuntimeMonitor(cfg)
    first = mon.record(latency_ms=500.0, tags=["a"], ts=1000.0)
    second = mon.record(latency_ms=500.0, tags=["a"], ts=1010.0)
    assert any(a["kind"] == "latency_p95" for a in first)
    assert not any(a["kind"] == "latency_p95" for a in second)


def test_volume_spike():
    mon = make_monitor()
    feed(mon, 30, 1000.0, BASE_TAGS)  # ~30 req/min baseline
    burst = []
    for i in range(150):
        burst += mon.record(latency_ms=500.0, tags=BASE_TAGS[:3], ts=1070.0 + i * 0.1)
    assert any(a["kind"] == "volume_spike" for a in burst)


def test_no_drift_verdict_before_baseline_or_window():
    mon = make_monitor()
    feed(mon, 10, 1000.0, BASE_TAGS)
    assert mon.drift_metrics()["baseline_ready"] is False
    feed(mon, 25, 1100.0, BASE_TAGS)
    assert mon.drift_metrics()["tag_jsd"] is None  # baseline ready, window not yet large enough


def test_persistence_roundtrip_and_clear(tmp_path):
    mon = make_monitor(tmp_path)
    feed(mon, 35, 1000.0, BASE_TAGS)
    reloaded = RuntimeMonitor(mon.config)
    assert len(reloaded.events()) == 35
    assert reloaded.drift_metrics()["baseline_ready"] is True
    reloaded.clear()
    assert RuntimeMonitor(mon.config).events() == []


def test_persisted_demo_and_unclassified_alerts_do_not_contaminate_live_metrics(tmp_path):
    log_dir = tmp_path / "mon"
    log_dir.mkdir()
    events_path = log_dir / "events.jsonl"
    alerts_path = log_dir / "alerts.jsonl"
    events_path.write_text(
        json.dumps({"ts": 1000, "latency_ms": 9000, "ok": True, "tags": ["demo"], "source": "demo"}) + "\n"
        + json.dumps({"ts": 1001, "latency_ms": 123, "ok": True, "tags": ["real"], "source": "test_own_image"}) + "\n"
    )
    alerts_path.write_text(json.dumps({"ts": 1000, "kind": "latency_p95", "severity": "medium"}) + "\n")
    original_events, original_alerts = events_path.read_bytes(), alerts_path.read_bytes()
    mon = RuntimeMonitor(MonitorConfig(log_dir=log_dir))
    assert mon.operational_metrics(now=1001)["total_requests"] == 1
    assert mon.operational_metrics(now=1001)["latency_p50_ms"] == 123
    assert mon.baseline_progress()[0] == 1
    assert not mon.alerts()
    with pytest.raises(ValueError, match="separate demo monitor"):
        mon.record(latency_ms=1, source="demo")
    assert events_path.read_bytes() == original_events
    assert alerts_path.read_bytes() == original_alerts


def test_new_live_alerts_have_persisted_provenance(tmp_path):
    mon = make_monitor(tmp_path, latency_p95_ms=10)
    mon.record(latency_ms=100, ts=1000)
    reloaded = RuntimeMonitor(mon.config)
    assert reloaded.alerts()[0]["traffic_scope"] == "live"


def test_reset_baseline_relearns():
    mon = make_monitor()
    feed(mon, 40, 1000.0, BASE_TAGS)
    mon.reset_baseline()
    assert mon.baseline_progress()[0] == 0
    assert mon.drift_metrics()["baseline_ready"] is False


def test_monitored_predict_records_and_preserves_return_value():
    mon = RuntimeMonitor(MonitorConfig(persist=False))
    logits = torch.tensor([[2.0, -2.0, 3.0]])
    pred = torch.tensor([[1, 0, 1]])

    def fake_predict(model, x, threshold=None, device=None):
        return logits, pred

    out = monitored_predict(None, torch.rand(1, 3, 8, 8), 0.5, "cpu", ["cat", "dog", "bird"],
                            monitor=mon, predict_fn=fake_predict)
    assert out[0] is logits and out[1] is pred
    ev = mon.events()[0]
    assert ev.ok and ev.tags == ["cat", "bird"] and 0.8 < ev.mean_conf < 1.0
    assert ev.input_mean is not None and ev.latency_ms >= 0


def test_monitored_predict_records_error_and_reraises():
    mon = RuntimeMonitor(MonitorConfig(persist=False))

    def failing(*args, **kwargs):
        raise RuntimeError("cuda oom")

    with pytest.raises(RuntimeError, match="cuda oom"):
        monitored_predict(None, torch.rand(1, 3, 4, 4), 0.5, "cpu", ["a"], monitor=mon, predict_fn=failing)
    ev = mon.events()[0]
    assert not ev.ok and "cuda oom" in ev.error


def test_telemetry_failure_never_breaks_inference():
    class BrokenMonitor:
        def record(self, **kwargs):
            raise OSError("disk full")

    logits, pred = torch.zeros(1, 2), torch.tensor([[1, 0]])
    out = monitored_predict(None, torch.rand(1, 3, 4, 4), 0.5, "cpu", ["a", "b"],
                            monitor=BrokenMonitor(), predict_fn=lambda *a, **k: (logits, pred))
    assert out[0] is logits


def test_dashboard_workspace_renders_with_and_without_data(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import monitoring.monitor as monitor_module

    monitor_module._MONITOR = RuntimeMonitor(MonitorConfig(persist=False))
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=60)
    assert "Runtime Monitoring" in app.sidebar.radio[0].options
    app.sidebar.radio[0].set_value("Runtime Monitoring").run(timeout=60)
    assert not app.exception
    assert any("No requests recorded yet" in item.value for item in app.markdown)

    monitor_module._MONITOR.record(latency_ms=123, tags=["real"])
    app.radio(key="mon_traffic_view").set_value("Demo traffic").run(timeout=60)
    app.button(key="mon_load_demo").click().run(timeout=60)
    assert not app.exception
    assert any("traffic is synthetic" in w.value for w in app.warning)
    app.selectbox(key="mon_demo_mode").set_value("With drift").run(timeout=60)
    app.button(key="mon_load_demo").click().run(timeout=60)
    assert not app.exception
    assert any("Tag distribution JSD" in item.value for item in app.markdown)
    assert len(monitor_module._MONITOR.events()) == 1
    assert not monitor_module._MONITOR.alerts()
    app.radio(key="mon_traffic_view").set_value("Live requests").run(timeout=60)
    assert not app.exception
    assert any("Requests recorded" in item.value and ">1<" in item.value for item in app.markdown)
    monitor_module._MONITOR = None
