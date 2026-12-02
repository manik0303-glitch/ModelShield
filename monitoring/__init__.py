"""ModelShield runtime monitoring.

Continuously observes a deployed RAM++ model for operational and behavioural
change, raises threshold-based alerts, and forwards selected alerts to an
Incident Response triage queue. Drift is a signal to investigate, never proof
of an attack.
"""
from monitoring.monitor import MonitorConfig, RuntimeMonitor, get_monitor
from monitoring.instrument import monitored_predict

__all__ = ["MonitorConfig", "RuntimeMonitor", "get_monitor", "monitored_predict"]
