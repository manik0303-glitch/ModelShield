"""Thread-safe JSON persistence store for Blue Team Registry, Evidence, Passports, Policies, and Audit Events."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from blue_team.models import (
    AdmissionPolicy,
    ModelRecord,
    SecurityEvidenceRecord,
    SecurityEvent,
    SecurityPassport,
)

DEFAULT_STORE_DIR = Path(__file__).resolve().parents[1] / "results" / "blue_team"


class BlueTeamStore:
    """Persistent JSON-backed storage for ModelShield Blue Team state."""

    def __init__(self, store_dir: Optional[str | Path] = None) -> None:
        env_dir = os.environ.get("MODELSHIELD_BLUE_TEAM_DIR")
        self.store_dir = Path(store_dir or env_dir or DEFAULT_STORE_DIR).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._registry_path = self.store_dir / "registry.json"
        self._evidence_path = self.store_dir / "evidence.json"
        self._passports_path = self.store_dir / "passports.json"
        self._policies_path = self.store_dir / "policies.json"
        self._events_path = self.store_dir / "audit_events.json"

        self._ensure_initialized()

    def _read_json(self, path: Path, default):
        if not path.is_file():
            return default
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return default
        return json.loads(raw)

    def _write_json(self, path: Path, payload) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)

    def _ensure_initialized(self) -> None:
        with self._lock:
            if not self._registry_path.is_file():
                self._write_json(self._registry_path, {"models": {}})
            if not self._evidence_path.is_file():
                self._write_json(self._evidence_path, {"evidence": {}})
            if not self._passports_path.is_file():
                self._write_json(self._passports_path, {"passports": {}})
            if not self._policies_path.is_file():
                default_policy = AdmissionPolicy()
                self._write_json(
                    self._policies_path,
                    {
                        "active_policy_id": default_policy.policy_id,
                        "policies": {default_policy.policy_id: default_policy.to_dict()},
                    },
                )
            if not self._events_path.is_file():
                self._write_json(self._events_path, {"events": []})

    # -------------------- Models --------------------
    def list_models(self) -> List[ModelRecord]:
        with self._lock:
            data = self._read_json(self._registry_path, {"models": {}})
            models = [ModelRecord.from_dict(v) for v in data.get("models", {}).values()]
            return sorted(models, key=lambda m: m.updated_at, reverse=True)

    def get_model(self, model_id: str) -> Optional[ModelRecord]:
        with self._lock:
            data = self._read_json(self._registry_path, {"models": {}})
            raw = data.get("models", {}).get(model_id)
            return ModelRecord.from_dict(raw) if raw else None

    def find_models_by_checkpoint_path(self, checkpoint_path: str | Path) -> List[ModelRecord]:
        target = str(Path(checkpoint_path).expanduser().resolve()).lower()
        return [
            m
            for m in self.list_models()
            if str(Path(m.checkpoint_path).expanduser().resolve()).lower() == target
        ]

    def save_model(self, model: ModelRecord) -> ModelRecord:
        with self._lock:
            data = self._read_json(self._registry_path, {"models": {}})
            data.setdefault("models", {})[model.model_id] = model.to_dict()
            self._write_json(self._registry_path, data)
            return model

    def delete_model(self, model_id: str) -> bool:
        with self._lock:
            data = self._read_json(self._registry_path, {"models": {}})
            models = data.get("models", {})
            if model_id not in models:
                return False
            del models[model_id]
            self._write_json(self._registry_path, data)
            return True

    # -------------------- Evidence --------------------
    def list_evidence(self, model_id: Optional[str] = None) -> List[SecurityEvidenceRecord]:
        with self._lock:
            data = self._read_json(self._evidence_path, {"evidence": {}})
            items = [SecurityEvidenceRecord.from_dict(v) for v in data.get("evidence", {}).values()]
            if model_id is not None:
                items = [e for e in items if e.model_id == model_id]
            return sorted(items, key=lambda e: e.bound_at, reverse=True)

    def get_evidence(self, evidence_id: str) -> Optional[SecurityEvidenceRecord]:
        with self._lock:
            data = self._read_json(self._evidence_path, {"evidence": {}})
            raw = data.get("evidence", {}).get(evidence_id)
            return SecurityEvidenceRecord.from_dict(raw) if raw else None

    def save_evidence(self, record: SecurityEvidenceRecord) -> SecurityEvidenceRecord:
        with self._lock:
            data = self._read_json(self._evidence_path, {"evidence": {}})
            data.setdefault("evidence", {})[record.evidence_id] = record.to_dict()
            self._write_json(self._evidence_path, data)
            return record

    # -------------------- Passports --------------------
    def list_passports(self, model_id: Optional[str] = None) -> List[SecurityPassport]:
        with self._lock:
            data = self._read_json(self._passports_path, {"passports": {}})
            items = [SecurityPassport.from_dict(v) for v in data.get("passports", {}).values()]
            if model_id is not None:
                items = [p for p in items if p.model_id == model_id]
            return sorted(items, key=lambda p: p.issued_at, reverse=True)

    def get_passport(self, passport_id: str) -> Optional[SecurityPassport]:
        with self._lock:
            data = self._read_json(self._passports_path, {"passports": {}})
            raw = data.get("passports", {}).get(passport_id)
            return SecurityPassport.from_dict(raw) if raw else None

    def save_passport(self, passport: SecurityPassport) -> SecurityPassport:
        with self._lock:
            data = self._read_json(self._passports_path, {"passports": {}})
            data.setdefault("passports", {})[passport.passport_id] = passport.to_dict()
            self._write_json(self._passports_path, data)
            return passport

    # -------------------- Policies --------------------
    def list_policies(self) -> List[AdmissionPolicy]:
        with self._lock:
            data = self._read_json(self._policies_path, {"policies": {}})
            return [AdmissionPolicy.from_dict(v) for v in data.get("policies", {}).values()]

    def get_policy(self, policy_id: Optional[str] = None) -> AdmissionPolicy:
        with self._lock:
            data = self._read_json(self._policies_path, {"policies": {}})
            target_id = policy_id or data.get("active_policy_id") or "rampp-zero-trust-default"
            raw = data.get("policies", {}).get(target_id)
            if raw:
                return AdmissionPolicy.from_dict(raw)
            default_policy = AdmissionPolicy()
            self.save_policy(default_policy, set_active=True)
            return default_policy

    def get_active_policy_id(self) -> str:
        with self._lock:
            data = self._read_json(self._policies_path, {})
            return str(data.get("active_policy_id") or "rampp-zero-trust-default")

    def save_policy(self, policy: AdmissionPolicy, *, set_active: bool = True) -> AdmissionPolicy:
        with self._lock:
            data = self._read_json(self._policies_path, {"active_policy_id": policy.policy_id, "policies": {}})
            data.setdefault("policies", {})[policy.policy_id] = policy.to_dict()
            if set_active or not data.get("active_policy_id"):
                data["active_policy_id"] = policy.policy_id
            self._write_json(self._policies_path, data)
            return policy

    # -------------------- Audit Events --------------------
    def append_event(self, event: SecurityEvent) -> SecurityEvent:
        with self._lock:
            data = self._read_json(self._events_path, {"events": []})
            events = list(data.get("events", []))
            events.append(event.to_dict())
            data["events"] = events
            self._write_json(self._events_path, data)
            return event

    def list_events(
        self,
        *,
        model_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[SecurityEvent]:
        with self._lock:
            data = self._read_json(self._events_path, {"events": []})
            events = [SecurityEvent.from_dict(e) for e in data.get("events", [])]
            if model_id is not None:
                events = [e for e in events if e.model_id == model_id]
            events.sort(key=lambda e: e.timestamp, reverse=True)
            if limit is not None and limit > 0:
                return events[:limit]
            return events
