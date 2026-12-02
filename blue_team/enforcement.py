"""Runtime admission enforcement helpers for protected ModelShield application paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from blue_team.gateway import AdmissionDeniedError, AdmissionGateway
from blue_team.models import AdmissionDecision, ModelStatus
from blue_team.store import BlueTeamStore

_DEFAULT_GATEWAY: Optional[AdmissionGateway] = None


def get_gateway(store_dir: Optional[str | Path] = None) -> AdmissionGateway:
    """Return a shared AdmissionGateway instance (or isolated one when store_dir is given)."""
    global _DEFAULT_GATEWAY
    if store_dir is not None:
        return AdmissionGateway(store=BlueTeamStore(store_dir=store_dir))
    if _DEFAULT_GATEWAY is None:
        _DEFAULT_GATEWAY = AdmissionGateway()
    return _DEFAULT_GATEWAY


def reset_cached_gateway() -> None:
    """Clear the cached singleton gateway (useful for tests or store switches)."""
    global _DEFAULT_GATEWAY
    _DEFAULT_GATEWAY = None


def enforce_checkpoint_admission(
    checkpoint_path: str | Path,
    *,
    operation: str = "runtime_inference",
    actor: str = "app_runtime",
    gateway: Optional[AdmissionGateway] = None,
    strict_unregistered: Optional[bool] = None,
) -> Optional[AdmissionDecision]:
    """
    Enforce Admission Gateway checks on a checkpoint path before protected inference.

    Behavior:
      - If the checkpoint IS registered in the Blue Team Registry, it MUST pass
        full admission (ACTIVE valid passport, non-quarantined, intact SHA-256).
        Otherwise AdmissionDeniedError is raised so revoked/quarantined/tampered
        models can never bypass the gateway.
      - If ``strict_unregistered`` is True (or ``MODELSHIELD_STRICT_GATEWAY=1``),
        unregistered checkpoints are also denied immediately.
    """
    gw = gateway or get_gateway()
    strict = (
        strict_unregistered
        if strict_unregistered is not None
        else os.environ.get("MODELSHIELD_STRICT_GATEWAY", "0") == "1"
    )
    matches = gw.store.find_models_by_checkpoint_path(checkpoint_path)
    if not matches and not strict:
        return None

    decision = gw.authorize_inference(
        checkpoint_path=checkpoint_path,
        operation=operation,
        actor=actor,
    )
    if not decision.allowed:
        raise AdmissionDeniedError(decision)
    return decision


def get_checkpoint_enforcement_summary(checkpoint_path: str | Path, gateway: Optional[AdmissionGateway] = None) -> dict:
    """Return non-raising admission status summary for UI status banners."""
    gw = gateway or get_gateway()
    matches = gw.store.find_models_by_checkpoint_path(checkpoint_path)
    if not matches:
        return {
            "registered": False,
            "status": "UNREGISTERED",
            "passport_id": None,
            "admitted": False,
        }
    approved = [m for m in matches if m.status == ModelStatus.APPROVED.value]
    model = approved[0] if approved else matches[0]
    return {
        "registered": True,
        "model_id": model.model_id,
        "status": model.status,
        "passport_id": model.active_passport_id,
        "admitted": model.status == ModelStatus.APPROVED.value and bool(model.active_passport_id),
    }
