"""
Structured schemas and data contracts for the ModelShield Semantic Security Firewall.

Designed to be independent of Streamlit and ready for integration with future
Blue Team modules (Passport & Admission Gateway, Runtime Monitoring, Policy Engine).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from blue_team.semantic_firewall.time_utils import parse_utc_timestamp, utc_now_iso


class RuleDecision(str, Enum):
    ALLOW = "ALLOW"
    HOLD = "HOLD"
    BLOCK = "BLOCK"


class RequestDecision(str, Enum):
    ALLOW = "ALLOW"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    BLOCK = "BLOCK"
    ERROR = "ERROR"


class FinalOutcome(str, Enum):
    """Mutually exclusive image-level final request outcomes."""

    ALLOWED = "ALLOWED"
    HELD = "HELD"
    BLOCKED = "BLOCKED"
    ERROR = "ERROR"


def compute_final_outcome(
    *,
    released_tags: List[str],
    held_tags: List[str],
    blocked_tags: List[str],
    rejected_tags: Optional[List[str]] = None,
    initial_decision: str = "",
    error: Optional[str] = None,
) -> FinalOutcome:
    """
    Canonical, mutually exclusive image-level outcome classifier.

    Priority: BLOCK > HOLD > ALLOW (no partial release).
    Every image maps to exactly one of: ERROR | BLOCKED | HELD | ALLOWED.
    """
    if error or str(initial_decision).upper() == RequestDecision.ERROR.value:
        return FinalOutcome.ERROR
    if blocked_tags or rejected_tags or str(initial_decision).upper() == RequestDecision.BLOCK.value:
        return FinalOutcome.BLOCKED
    if held_tags:
        return FinalOutcome.HELD
    return FinalOutcome.ALLOWED


@dataclass
class ImageValidationResult:
    valid: bool
    error: Optional[str] = None
    filename: str = ""
    file_size_bytes: int = 0
    format: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    sha256: str = ""
    rgb_image: Optional[Any] = field(default=None, repr=False)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "error": self.error,
            "filename": self.filename,
            "file_size_bytes": self.file_size_bytes,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "sha256": self.sha256,
        }


@dataclass
class PolicyRule:
    tag: str
    decision: RuleDecision
    reason: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "decision": self.decision.value,
            "reason": self.reason,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyRule:
        return cls(
            tag=str(data["tag"]).strip().lower(),
            decision=RuleDecision(str(data["decision"]).upper()),
            reason=str(data.get("reason", "")),
            updated_at=str(data.get("updated_at", "")),
        )


@dataclass
class PolicyProfile:
    policy_id: str
    version: str
    name: str
    description: str = ""
    rules: Dict[str, PolicyRule] = field(default_factory=dict)
    default_decision: RuleDecision = RuleDecision.ALLOW
    block_request_on_blocked_tag: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "rules": {k: v.to_dict() for k, v in self.rules.items()},
            "default_decision": self.default_decision.value,
            "block_request_on_blocked_tag": self.block_request_on_blocked_tag,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyProfile:
        raw_rules = data.get("rules", {})
        parsed_rules: Dict[str, PolicyRule] = {}
        for _, v in raw_rules.items():
            if isinstance(v, dict):
                rule = PolicyRule.from_dict(v)
                parsed_rules[rule.tag] = rule
        return cls(
            policy_id=str(data["policy_id"]),
            version=str(data.get("version", "1.0.0")),
            name=str(data.get("name", data["policy_id"])),
            description=str(data.get("description", "")),
            rules=parsed_rules,
            default_decision=RuleDecision(str(data.get("default_decision", "ALLOW")).upper()),
            block_request_on_blocked_tag=bool(data.get("block_request_on_blocked_tag", True)),
        )


@dataclass
class TagDecisionDetail:
    tag: str
    decision: RuleDecision
    rule_source: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "decision": self.decision.value,
            "rule_source": self.rule_source,
            "reason": self.reason,
        }


@dataclass
class InitialEvaluationRecord:
    """Immutable record of initial inference and policy evaluation (Record A)."""

    request_id: str
    original_tags: List[str]
    initially_allowed_tags: List[str]
    initially_held_tags: List[str]
    initially_blocked_tags: List[str]
    initial_decision: str
    policy_id: str
    policy_version: str
    timestamp_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "original_tags": list(self.original_tags),
            "initially_allowed_tags": list(self.initially_allowed_tags),
            "initially_held_tags": list(self.initially_held_tags),
            "initially_blocked_tags": list(self.initially_blocked_tags),
            "initial_decision": self.initial_decision,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InitialEvaluationRecord:
        return cls(
            request_id=str(data.get("request_id", "")),
            original_tags=list(data.get("original_tags", [])),
            initially_allowed_tags=list(data.get("initially_allowed_tags", [])),
            initially_held_tags=list(data.get("initially_held_tags", [])),
            initially_blocked_tags=list(data.get("initially_blocked_tags", [])),
            initial_decision=str(data.get("initial_decision", "")),
            policy_id=str(data.get("policy_id", "")),
            policy_version=str(data.get("policy_version", "")),
            timestamp_utc=parse_utc_timestamp(data.get("timestamp_utc")).isoformat(),
        )


@dataclass
class HumanReviewAction:
    """Immutable record of a single human review action on a held tag (Record B)."""

    reviewer: str
    tag: str
    original_decision: str
    final_decision: str
    reason: str
    timestamp: str
    review_id: str = field(default_factory=lambda: f"rev-{uuid.uuid4().hex[:10]}")
    request_id: str = ""
    action: str = ""  # "APPROVE" or "REJECT"

    def __post_init__(self) -> None:
        if not self.review_id:
            self.review_id = f"rev-{uuid.uuid4().hex[:10]}"
        if not self.action:
            fd = self.final_decision.upper()
            if "APPROV" in fd:
                self.action = "APPROVE"
            elif "REJECT" in fd or "BLOCK" in fd:
                self.action = "REJECT"
        if self.timestamp:
            self.timestamp = parse_utc_timestamp(self.timestamp).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_id": self.review_id,
            "request_id": self.request_id,
            "tag": self.tag,
            "reviewer": self.reviewer,
            "action": self.action,
            "original_decision": self.original_decision,
            "final_decision": self.final_decision,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> HumanReviewAction:
        return cls(
            review_id=str(data.get("review_id") or f"rev-{uuid.uuid4().hex[:10]}"),
            request_id=str(data.get("request_id", "")),
            reviewer=str(data.get("reviewer", "operator")),
            tag=str(data.get("tag", "")),
            action=str(data.get("action", "")),
            original_decision=str(data.get("original_decision", "HOLD")),
            final_decision=str(data.get("final_decision", "")),
            reason=str(data.get("reason", "")),
            timestamp=str(data.get("timestamp", "")),
        )


@dataclass
class FinalDispositionRecord:
    """Record of the current/final request disposition after policy and review (Record C)."""

    released_tags: List[str]
    held_tags: List[str]
    blocked_tags: List[str]
    rejected_tags: List[str]
    final_outcome: str
    completion_timestamp_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "released_tags": list(self.released_tags),
            "held_tags": list(self.held_tags),
            "blocked_tags": list(self.blocked_tags),
            "rejected_tags": list(self.rejected_tags),
            "final_outcome": self.final_outcome,
            "completion_timestamp_utc": self.completion_timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FinalDispositionRecord:
        return cls(
            released_tags=list(data.get("released_tags", [])),
            held_tags=list(data.get("held_tags", [])),
            blocked_tags=list(data.get("blocked_tags", [])),
            rejected_tags=list(data.get("rejected_tags", [])),
            final_outcome=str(data.get("final_outcome", FinalOutcome.ERROR.value)),
            completion_timestamp_utc=parse_utc_timestamp(
                data.get("completion_timestamp_utc")
            ).isoformat(),
        )


@dataclass
class FirewallResult:
    request_id: str
    model_identity: str
    original_tags: List[str]
    allowed_tags: List[str]
    held_tags: List[str]
    blocked_tags: List[str]
    released_tags: List[str]
    final_decision: RequestDecision
    policy_id: str
    policy_version: str
    decision_reasons: List[str]
    timestamp: str
    input_hash: str
    tag_details: List[TagDecisionDetail] = field(default_factory=list)
    event_id: Optional[str] = None
    error: Optional[str] = None
    final_outcome: FinalOutcome = FinalOutcome.ALLOWED
    batch_id: Optional[str] = None
    filename: str = ""
    processing_time_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "event_id": self.event_id,
            "batch_id": self.batch_id,
            "filename": self.filename,
            "model_identity": self.model_identity,
            "original_tags": list(self.original_tags),
            "allowed_tags": list(self.allowed_tags),
            "held_tags": list(self.held_tags),
            "blocked_tags": list(self.blocked_tags),
            "released_tags": list(self.released_tags),
            "initial_decision": self.final_decision.value,
            "final_decision": self.final_decision.value,
            "final_outcome": self.final_outcome.value,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "decision_reasons": list(self.decision_reasons),
            "tag_details": [d.to_dict() for d in self.tag_details],
            "timestamp": self.timestamp,
            "input_hash": self.input_hash,
            "processing_time_ms": self.processing_time_ms,
            "error": self.error,
        }


@dataclass
class SecurityEvent:
    event_id: str
    timestamp: str
    request_id: str
    model_identity: str
    input_hash: str
    original_tags: List[str]
    released_tags: List[str]
    held_tags: List[str]
    blocked_tags: List[str]
    policy_id: str
    policy_version: str
    final_decision: str
    decision_reasons: List[str]
    review_actions: List[HumanReviewAction] = field(default_factory=list)
    # New structured audit fields (populated automatically if omitted)
    initial_decision: str = ""
    initially_allowed_tags: List[str] = field(default_factory=list)
    initially_held_tags: List[str] = field(default_factory=list)
    initially_blocked_tags: List[str] = field(default_factory=list)
    human_approved_tags: List[str] = field(default_factory=list)
    rejected_tags: List[str] = field(default_factory=list)
    final_outcome: str = ""
    completion_timestamp: str = ""
    initial_evaluation: Optional[InitialEvaluationRecord] = None
    final_disposition: Optional[FinalDispositionRecord] = None
    batch_id: Optional[str] = None
    filename: str = ""
    image_ref: Optional[str] = None
    tag_reasons: Dict[str, str] = field(default_factory=dict)
    event_type: str = "INFERENCE"  # "INFERENCE" or "HUMAN_REVIEW"
    reviewed_tag: str = ""
    review_action_type: str = ""  # "APPROVE" or "REJECT"
    previous_disposition: str = ""
    new_disposition: str = ""
    processing_time_ms: Optional[float] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        self.timestamp = parse_utc_timestamp(self.timestamp).isoformat() if self.timestamp else utc_now_iso()
        if not self.initial_decision:
            if self.review_actions:
                self.initial_decision = RequestDecision.REVIEW_REQUIRED.value
            else:
                self.initial_decision = self.final_decision or RequestDecision.ERROR.value

        if not self.initially_allowed_tags and not self.initially_held_tags and not self.initially_blocked_tags:
            reviewed_tags = {r.tag for r in self.review_actions}
            self.initially_held_tags = sorted(set(self.held_tags) | reviewed_tags)
            self.initially_allowed_tags = [
                t for t in self.released_tags if t not in reviewed_tags
            ]
            self.initially_blocked_tags = [
                t for t in self.blocked_tags if t not in reviewed_tags
            ]

        if not self.human_approved_tags and self.review_actions:
            self.human_approved_tags = [
                r.tag for r in self.review_actions if r.action == "APPROVE"
            ]

        if not self.rejected_tags and self.review_actions:
            self.rejected_tags = [
                r.tag for r in self.review_actions if r.action == "REJECT"
            ]

        if not self.final_outcome:
            self.final_outcome = compute_final_outcome(
                released_tags=self.released_tags,
                held_tags=self.held_tags,
                blocked_tags=self.blocked_tags,
                rejected_tags=self.rejected_tags,
                initial_decision=self.initial_decision,
                error=self.error,
            ).value

        if not self.completion_timestamp:
            if self.review_actions:
                self.completion_timestamp = self.review_actions[-1].timestamp
            else:
                self.completion_timestamp = self.timestamp
        else:
            self.completion_timestamp = parse_utc_timestamp(self.completion_timestamp).isoformat()

        if self.initial_evaluation is None:
            self.initial_evaluation = InitialEvaluationRecord(
                request_id=self.request_id,
                original_tags=list(self.original_tags),
                initially_allowed_tags=list(self.initially_allowed_tags),
                initially_held_tags=list(self.initially_held_tags),
                initially_blocked_tags=list(self.initially_blocked_tags),
                initial_decision=self.initial_decision,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                timestamp_utc=self.timestamp,
            )

        if self.final_disposition is None:
            self.final_disposition = FinalDispositionRecord(
                released_tags=list(self.released_tags),
                held_tags=list(self.held_tags),
                blocked_tags=list(self.blocked_tags),
                rejected_tags=list(self.rejected_tags),
                final_outcome=self.final_outcome,
                completion_timestamp_utc=self.completion_timestamp,
            )

    def refresh_disposition(self, completion_timestamp_utc: Optional[str] = None) -> None:
        """Recomputes final_outcome and final_disposition from current tag lists."""
        ts = parse_utc_timestamp(completion_timestamp_utc).isoformat() if completion_timestamp_utc else utc_now_iso()
        self.final_outcome = compute_final_outcome(
            released_tags=self.released_tags,
            held_tags=self.held_tags,
            blocked_tags=self.blocked_tags,
            rejected_tags=self.rejected_tags,
            initial_decision=self.initial_decision,
            error=self.error,
        ).value
        self.completion_timestamp = ts
        self.final_disposition = FinalDispositionRecord(
            released_tags=list(self.released_tags),
            held_tags=list(self.held_tags),
            blocked_tags=list(self.blocked_tags),
            rejected_tags=list(self.rejected_tags),
            final_outcome=self.final_outcome,
            completion_timestamp_utc=ts,
        )

    @property
    def review_status(self) -> str:
        if self.held_tags:
            return "PENDING_REVIEW"
        if self.review_actions:
            return "REVIEWED"
        return "NO_REVIEW_REQUIRED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "batch_id": self.batch_id,
            "filename": self.filename,
            "model_identity": self.model_identity,
            "input_hash": self.input_hash,
            "original_tags": list(self.original_tags),
            "initially_allowed_tags": list(self.initially_allowed_tags),
            "initially_held_tags": list(self.initially_held_tags),
            "initially_blocked_tags": list(self.initially_blocked_tags),
            "released_tags": list(self.released_tags),
            "held_tags": list(self.held_tags),
            "blocked_tags": list(self.blocked_tags),
            "human_approved_tags": list(self.human_approved_tags),
            "rejected_tags": list(self.rejected_tags),
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "initial_decision": self.initial_decision,
            "final_decision": self.final_decision,
            "final_outcome": self.final_outcome,
            "completion_timestamp": self.completion_timestamp,
            "decision_reasons": list(self.decision_reasons),
            "initial_evaluation": self.initial_evaluation.to_dict() if self.initial_evaluation else None,
            "review_actions": [r.to_dict() for r in self.review_actions],
            "final_disposition": self.final_disposition.to_dict() if self.final_disposition else None,
            "image_ref": self.image_ref,
            "tag_reasons": dict(self.tag_reasons),
            "event_type": self.event_type,
            "reviewed_tag": self.reviewed_tag,
            "review_action_type": self.review_action_type,
            "previous_disposition": self.previous_disposition,
            "new_disposition": self.new_disposition,
            "processing_time_ms": self.processing_time_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SecurityEvent:
        raw_init = data.get("initial_evaluation")
        init_eval = InitialEvaluationRecord.from_dict(raw_init) if isinstance(raw_init, dict) else None
        raw_disp = data.get("final_disposition")
        final_disp = FinalDispositionRecord.from_dict(raw_disp) if isinstance(raw_disp, dict) else None

        review_actions = [
            HumanReviewAction.from_dict(r)
            for r in data.get("review_actions", [])
            if isinstance(r, dict)
        ]
        req_id = str(data["request_id"])
        for r in review_actions:
            if not r.request_id:
                r.request_id = req_id

        return cls(
            event_id=str(data["event_id"]),
            timestamp=str(data["timestamp"]),
            request_id=req_id,
            model_identity=str(data.get("model_identity", "unknown")),
            input_hash=str(data.get("input_hash", "")),
            original_tags=list(data.get("original_tags", [])),
            released_tags=list(data.get("released_tags", [])),
            held_tags=list(data.get("held_tags", [])),
            blocked_tags=list(data.get("blocked_tags", [])),
            policy_id=str(data.get("policy_id", "")),
            policy_version=str(data.get("policy_version", "")),
            final_decision=str(data.get("final_decision", "ERROR")),
            decision_reasons=list(data.get("decision_reasons", [])),
            review_actions=review_actions,
            initial_decision=str(data.get("initial_decision", "")),
            initially_allowed_tags=list(
                data.get("initially_allowed_tags", init_eval.initially_allowed_tags if init_eval else [])
            ),
            initially_held_tags=list(
                data.get("initially_held_tags", init_eval.initially_held_tags if init_eval else [])
            ),
            initially_blocked_tags=list(
                data.get("initially_blocked_tags", init_eval.initially_blocked_tags if init_eval else [])
            ),
            human_approved_tags=list(data.get("human_approved_tags", [])),
            rejected_tags=list(
                data.get("rejected_tags", final_disp.rejected_tags if final_disp else [])
            ),
            final_outcome=str(
                data.get("final_outcome", final_disp.final_outcome if final_disp else "")
            ),
            completion_timestamp=str(
                data.get("completion_timestamp", final_disp.completion_timestamp_utc if final_disp else "")
            ),
            initial_evaluation=init_eval,
            final_disposition=final_disp,
            batch_id=data.get("batch_id"),
            filename=str(data.get("filename", "")),
            image_ref=data.get("image_ref"),
            tag_reasons=dict(data.get("tag_reasons", {})) if isinstance(data.get("tag_reasons"), dict) else {},
            event_type=str(data.get("event_type", "INFERENCE")),
            reviewed_tag=str(data.get("reviewed_tag", "")),
            review_action_type=str(data.get("review_action_type", "")),
            previous_disposition=str(data.get("previous_disposition", "")),
            new_disposition=str(data.get("new_disposition", "")),
            processing_time_ms=data.get("processing_time_ms"),
            error=data.get("error"),
        )


@dataclass
class FirewallHealth:
    status: str
    active_policy_id: str
    active_policy_version: str
    total_requests: int
    allowed_requests: int
    held_requests: int
    blocked_requests: int
    error_requests: int

    @property
    def review_required_requests(self) -> int:
        return self.held_requests

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchSummary:
    batch_id: str
    created_at_utc: str
    completed_at_utc: str
    archive_name: str
    policy_id: str
    policy_version: str
    total_discovered: int
    supported_count: int
    unsupported_files: List[str] = field(default_factory=list)
    validated_count: int = 0
    processed_count: int = 0
    error_count: int = 0
    request_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BatchSummary:
        return cls(
            batch_id=str(data["batch_id"]),
            created_at_utc=parse_utc_timestamp(data.get("created_at_utc")).isoformat(),
            completed_at_utc=parse_utc_timestamp(data.get("completed_at_utc")).isoformat(),
            archive_name=str(data.get("archive_name", "")),
            policy_id=str(data.get("policy_id", "")),
            policy_version=str(data.get("policy_version", "")),
            total_discovered=int(data.get("total_discovered", 0)),
            supported_count=int(data.get("supported_count", 0)),
            unsupported_files=list(data.get("unsupported_files", [])),
            validated_count=int(data.get("validated_count", 0)),
            processed_count=int(data.get("processed_count", 0)),
            error_count=int(data.get("error_count", 0)),
            request_ids=list(data.get("request_ids", [])),
        )
