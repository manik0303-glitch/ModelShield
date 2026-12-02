"""Core domain models for the ModelShield Blue Team Security Passport & Admission Gateway."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def parse_iso_utc(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class ModelStatus(str, Enum):
    REGISTERED = "REGISTERED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"


class PassportStatus(str, Enum):
    ACTIVE = "ACTIVE"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"
    SUSPENDED = "SUSPENDED"


class CheckStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"


class AdmissionVerdict(str, Enum):
    ADMIT = "ADMIT"
    DENY = "DENY"
    QUARANTINE = "QUARANTINE"


@dataclass
class StaticSafetyReport:
    """Result of non-executing static checkpoint inspection."""

    safe: bool
    format_type: str
    sha256: str
    file_size_bytes: int
    pickle_ops_scanned: int = 0
    referenced_globals: List[str] = field(default_factory=list)
    blocked_globals: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    archive_entries: List[str] = field(default_factory=list)
    scanned_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StaticSafetyReport":
        return cls(
            safe=bool(data.get("safe", False)),
            format_type=str(data.get("format_type", "unknown")),
            sha256=str(data.get("sha256", "")),
            file_size_bytes=int(data.get("file_size_bytes", 0)),
            pickle_ops_scanned=int(data.get("pickle_ops_scanned", 0)),
            referenced_globals=list(data.get("referenced_globals", [])),
            blocked_globals=list(data.get("blocked_globals", [])),
            warnings=list(data.get("warnings", [])),
            errors=list(data.get("errors", [])),
            archive_entries=list(data.get("archive_entries", [])),
            scanned_at=str(data.get("scanned_at", utc_now_iso())),
        )


@dataclass
class ModelRecord:
    """Registered AI model version with provenance and integrity state."""

    model_id: str
    name: str
    version: str
    architecture: str
    checkpoint_path: str
    sha256: str
    file_size_bytes: int
    provenance: Dict[str, Any] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    status: str = ModelStatus.REGISTERED.value
    registered_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    registered_by: str = "operator"
    active_passport_id: Optional[str] = None
    quarantine_reason: Optional[str] = None
    static_safety: Optional[Dict[str, Any]] = None
    is_demo_artifact: bool = False
    deployment_tier: str = "production"  # production | research_sandbox

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelRecord":
        is_demo = bool(data.get("is_demo_artifact", False))
        default_tier = "research_sandbox" if is_demo else "production"
        return cls(
            model_id=str(data["model_id"]),
            name=str(data.get("name", data["model_id"])),
            version=str(data.get("version", "1.0.0")),
            architecture=str(data.get("architecture", "ram_plus_swin_large")),
            checkpoint_path=str(data.get("checkpoint_path", "")),
            sha256=str(data.get("sha256", "")),
            file_size_bytes=int(data.get("file_size_bytes", 0)),
            provenance=dict(data.get("provenance", {})),
            config=dict(data.get("config", {})),
            status=str(data.get("status", ModelStatus.REGISTERED.value)),
            registered_at=str(data.get("registered_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            registered_by=str(data.get("registered_by", "operator")),
            active_passport_id=data.get("active_passport_id"),
            quarantine_reason=data.get("quarantine_reason"),
            static_safety=data.get("static_safety"),
            is_demo_artifact=is_demo,
            deployment_tier=str(data.get("deployment_tier", default_tier)),
        )


@dataclass
class SecurityEvidenceRecord:
    """Security evaluation evidence bound to an exact model version and checkpoint hash."""

    evidence_id: str
    model_id: str
    model_version: str
    checkpoint_sha256: str
    source_module: str  # regression_gate | ci_gate | red_team_orchestrator | gradient_masking | static_safety
    status: str  # PASS | WARN | FAIL | NOT_RUN | INCONCLUSIVE
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    atlas_mappings: List[Dict[str, Any]] = field(default_factory=list)
    evaluation_config: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    source_ref: Optional[str] = None
    generated_at: str = field(default_factory=utc_now_iso)
    bound_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecurityEvidenceRecord":
        return cls(
            evidence_id=str(data["evidence_id"]),
            model_id=str(data["model_id"]),
            model_version=str(data.get("model_version", "")),
            checkpoint_sha256=str(data.get("checkpoint_sha256", "")),
            source_module=str(data.get("source_module", "unknown")),
            status=str(data.get("status", CheckStatus.NOT_RUN.value)),
            summary=str(data.get("summary", "")),
            metrics=dict(data.get("metrics", {})),
            atlas_mappings=list(data.get("atlas_mappings", [])),
            evaluation_config=dict(data.get("evaluation_config", {})),
            limitations=list(data.get("limitations", [])),
            source_ref=data.get("source_ref"),
            generated_at=str(data.get("generated_at", utc_now_iso())),
            bound_at=str(data.get("bound_at", utc_now_iso())),
        )


@dataclass
class AdmissionPolicy:
    """Configurable Zero-Trust security approval policy for model admission."""

    policy_id: str = "rampp-zero-trust-default"
    name: str = "RAM++ Zero-Trust Admission Policy"
    description: str = (
        "Requires verified static safety, matching SHA-256 fingerprint, fresh "
        "regression/CI gate evidence with ATLAS mappings, and no blocking findings."
    )
    require_static_safety_pass: bool = True
    require_sha256_match: bool = True
    require_regression_or_ci_evidence: bool = True
    allow_regression_warn: bool = True
    require_atlas_coverage: bool = True
    max_evidence_age_hours: float = 168.0
    min_pgd_semantic_consistency: float = 0.0
    min_fgsm_tag_retention: float = 50.0
    require_red_team_evidence: bool = False
    max_red_team_tag_loss_rate: float = 95.0
    reject_gradient_masking_warning: bool = True
    allow_gradient_masking_not_run: bool = True
    passport_ttl_hours: float = 168.0
    auto_quarantine_on_tamper: bool = True
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdmissionPolicy":
        defaults = cls()
        return cls(
            policy_id=str(data.get("policy_id", defaults.policy_id)),
            name=str(data.get("name", defaults.name)),
            description=str(data.get("description", defaults.description)),
            require_static_safety_pass=bool(data.get("require_static_safety_pass", defaults.require_static_safety_pass)),
            require_sha256_match=bool(data.get("require_sha256_match", defaults.require_sha256_match)),
            require_regression_or_ci_evidence=bool(
                data.get("require_regression_or_ci_evidence", defaults.require_regression_or_ci_evidence)
            ),
            allow_regression_warn=bool(data.get("allow_regression_warn", defaults.allow_regression_warn)),
            require_atlas_coverage=bool(data.get("require_atlas_coverage", defaults.require_atlas_coverage)),
            max_evidence_age_hours=float(data.get("max_evidence_age_hours", defaults.max_evidence_age_hours)),
            min_pgd_semantic_consistency=float(
                data.get("min_pgd_semantic_consistency", defaults.min_pgd_semantic_consistency)
            ),
            min_fgsm_tag_retention=float(data.get("min_fgsm_tag_retention", defaults.min_fgsm_tag_retention)),
            require_red_team_evidence=bool(data.get("require_red_team_evidence", defaults.require_red_team_evidence)),
            max_red_team_tag_loss_rate=float(
                data.get("max_red_team_tag_loss_rate", defaults.max_red_team_tag_loss_rate)
            ),
            reject_gradient_masking_warning=bool(
                data.get("reject_gradient_masking_warning", defaults.reject_gradient_masking_warning)
            ),
            allow_gradient_masking_not_run=bool(
                data.get("allow_gradient_masking_not_run", defaults.allow_gradient_masking_not_run)
            ),
            passport_ttl_hours=float(data.get("passport_ttl_hours", defaults.passport_ttl_hours)),
            auto_quarantine_on_tamper=bool(data.get("auto_quarantine_on_tamper", defaults.auto_quarantine_on_tamper)),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )


@dataclass
class PipelineCheckpoint:
    """Single stage verdict inside the model admission pipeline."""

    stage_id: str
    label: str
    status: str  # PASS | WARN | FAIL | NOT_RUN
    detail: str
    evidence_ref: Optional[str] = None
    atlas_techniques: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyEvaluationResult:
    """Full stage-by-stage policy evaluation result for a registered model."""

    model_id: str
    model_version: str
    checkpoint_sha256: str
    policy_id: str
    eligible_for_passport: bool
    overall_status: str  # PASS | WARN | FAIL
    summary: str
    stages: List[PipelineCheckpoint] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    matched_evidence_ids: List[str] = field(default_factory=list)
    atlas_techniques: List[Dict[str, Any]] = field(default_factory=list)
    evaluated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["stages"] = [s.to_dict() for s in self.stages]
        return d


@dataclass
class SecurityPassport:
    """Verifiable digital security passport bound to a specific model artifact."""

    passport_id: str
    model_id: str
    model_name: str
    model_version: str
    architecture: str
    checkpoint_sha256: str
    provenance: Dict[str, Any]
    policy_id: str
    policy_compliance: Dict[str, Any]
    evidence_refs: List[Dict[str, Any]]
    atlas_techniques: List[Dict[str, Any]]
    status: str = PassportStatus.ACTIVE.value
    issued_at: str = field(default_factory=utc_now_iso)
    expires_at: str = field(default_factory=utc_now_iso)
    issued_by: str = "ModelShield-Admission-Authority"
    revoked_at: Optional[str] = None
    revocation_reason: Optional[str] = None
    revoked_by: Optional[str] = None
    renewal_count: int = 0
    limitations: List[str] = field(default_factory=list)
    signature_digest: str = ""

    def canonical_payload(self) -> Dict[str, Any]:
        """Return deterministic payload covered by the tamper-evident digest."""
        return {
            "passport_id": self.passport_id,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "architecture": self.architecture,
            "checkpoint_sha256": self.checkpoint_sha256,
            "provenance": self.provenance,
            "policy_id": self.policy_id,
            "policy_compliance": self.policy_compliance,
            "evidence_refs": self.evidence_refs,
            "atlas_techniques": self.atlas_techniques,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "issued_by": self.issued_by,
            "renewal_count": self.renewal_count,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecurityPassport":
        return cls(
            passport_id=str(data["passport_id"]),
            model_id=str(data["model_id"]),
            model_name=str(data.get("model_name", data["model_id"])),
            model_version=str(data.get("model_version", "1.0.0")),
            architecture=str(data.get("architecture", "")),
            checkpoint_sha256=str(data.get("checkpoint_sha256", "")),
            provenance=dict(data.get("provenance", {})),
            policy_id=str(data.get("policy_id", "")),
            policy_compliance=dict(data.get("policy_compliance", {})),
            evidence_refs=list(data.get("evidence_refs", [])),
            atlas_techniques=list(data.get("atlas_techniques", [])),
            status=str(data.get("status", PassportStatus.ACTIVE.value)),
            issued_at=str(data.get("issued_at", utc_now_iso())),
            expires_at=str(data.get("expires_at", utc_now_iso())),
            issued_by=str(data.get("issued_by", "ModelShield-Admission-Authority")),
            revoked_at=data.get("revoked_at"),
            revocation_reason=data.get("revocation_reason"),
            revoked_by=data.get("revoked_by"),
            renewal_count=int(data.get("renewal_count", 0)),
            limitations=list(data.get("limitations", [])),
            signature_digest=str(data.get("signature_digest", "")),
        )


@dataclass
class AdmissionDecision:
    """Authoritative runtime decision returned by the Admission Gateway."""

    decision_id: str
    allowed: bool
    verdict: str  # ADMIT | DENY | QUARANTINE
    model_id: str
    model_version: Optional[str]
    checkpoint_sha256: Optional[str]
    passport_id: Optional[str]
    passport_status: Optional[str]
    operation: str
    reason: str
    checks: List[Dict[str, Any]] = field(default_factory=list)
    atlas_techniques: List[str] = field(default_factory=list)
    decided_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SecurityEvent:
    """Persistent security audit event for compliance and downstream Blue Team modules."""

    event_id: str
    timestamp: str
    event_type: str
    severity: str  # INFO | WARN | HIGH | CRITICAL
    actor: str
    model_id: Optional[str] = None
    passport_id: Optional[str] = None
    verdict: Optional[str] = None
    reason: str = ""
    atlas_techniques: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecurityEvent":
        return cls(
            event_id=str(data["event_id"]),
            timestamp=str(data.get("timestamp", utc_now_iso())),
            event_type=str(data.get("event_type", "UNKNOWN")),
            severity=str(data.get("severity", "INFO")),
            actor=str(data.get("actor", "system")),
            model_id=data.get("model_id"),
            passport_id=data.get("passport_id"),
            verdict=data.get("verdict"),
            reason=str(data.get("reason", "")),
            atlas_techniques=list(data.get("atlas_techniques", [])),
            details=dict(data.get("details", {})),
        )
