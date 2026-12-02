"""
Core Semantic Security Firewall Engine (Streamlit-independent).

Enforces configurable tag-level policies between the existing RAM++ inference
pipeline and downstream consumers, maintains auditable security events, and
supports human-in-the-loop review for held tags and ZIP batch processing.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

from PIL import Image

from blue_team.semantic_firewall.event_logger import FirewallEventLogger
from blue_team.semantic_firewall.image_validation import validate_image_input
from blue_team.semantic_firewall.policy import SemanticPolicyEngine, build_default_profiles
from blue_team.semantic_firewall.schemas import (
    BatchSummary,
    FinalOutcome,
    FirewallHealth,
    FirewallResult,
    HumanReviewAction,
    ImageValidationResult,
    PolicyProfile,
    RequestDecision,
    RuleDecision,
    SecurityEvent,
    compute_final_outcome,
)
from blue_team.semantic_firewall.storage import DEFAULT_STORAGE_DIR, FirewallStorage
from blue_team.semantic_firewall.time_utils import parse_utc_timestamp, utc_now_iso
from evaluation.semantic_consistency import _normalize_tags


def get_latest_request_events(events: List[SecurityEvent]) -> List[SecurityEvent]:
    """
    Returns the latest SecurityEvent for each unique request_id.
    Preserves chronological order (newest first) while ensuring each request
    is counted exactly once regardless of how many review events it has.
    """
    ordered = sorted(events, key=lambda e: parse_utc_timestamp(e.timestamp))
    latest_by_req: Dict[str, SecurityEvent] = {}
    for ev in ordered:
        latest_by_req[ev.request_id] = ev
    return sorted(
        latest_by_req.values(),
        key=lambda e: parse_utc_timestamp(e.timestamp),
        reverse=True,
    )


def compute_outcome_counts(events: List[SecurityEvent]) -> Dict[str, int]:
    """
    Computes mutually exclusive image-level outcome counts from the latest state
    of each unique request_id.
    Total Requests == ALLOWED + HELD + BLOCKED + ERROR.
    """
    counts = {
        FinalOutcome.ALLOWED.value: 0,
        FinalOutcome.HELD.value: 0,
        FinalOutcome.BLOCKED.value: 0,
        FinalOutcome.ERROR.value: 0,
    }
    for ev in get_latest_request_events(events):
        outcome = ev.final_outcome
        if outcome not in counts:
            outcome = compute_final_outcome(
                released_tags=ev.released_tags,
                held_tags=ev.held_tags,
                blocked_tags=ev.blocked_tags,
                rejected_tags=ev.rejected_tags,
                initial_decision=ev.initial_decision,
                error=ev.error,
            ).value
        counts[outcome] += 1
    return counts


class SemanticSecurityFirewall:
    """
    Policy-enforcement layer for RAM++ image tagging outputs.

    Cleanly decoupled from Streamlit so it can be unit-tested independently and
    integrated with future Blue Team modules (Passport Gateway, Runtime Monitoring,
    Policy Engine).
    """

    def __init__(self, storage_dir: Union[str, Path] = DEFAULT_STORAGE_DIR):
        self.storage = FirewallStorage(storage_dir)
        self.logger = FirewallEventLogger(self.storage)
        self.active_policy_id, self.profiles = self.storage.load_policies()
        self.policy_engine = SemanticPolicyEngine(self.profiles[self.active_policy_id])

    # ── Policy Management ────────────────────────────────────────────────────

    def get_active_profile(self) -> PolicyProfile:
        return self.profiles[self.active_policy_id]

    def list_profiles(self) -> Dict[str, PolicyProfile]:
        return dict(self.profiles)

    def set_active_profile(self, policy_id: str) -> PolicyProfile:
        if policy_id not in self.profiles:
            raise KeyError(f"Unknown policy profile '{policy_id}'.")
        self.active_policy_id = policy_id
        self.policy_engine = SemanticPolicyEngine(self.profiles[policy_id])
        self.storage.save_policies(self.active_policy_id, self.profiles)
        return self.profiles[policy_id]

    def add_or_update_rule(self, tag: str, decision: RuleDecision, reason: str = "") -> None:
        self.policy_engine.set_rule(tag, decision, reason)
        self.storage.save_policies(self.active_policy_id, self.profiles)

    def remove_rule(self, tag: str) -> bool:
        removed = self.policy_engine.remove_rule(tag)
        if removed:
            self.storage.save_policies(self.active_policy_id, self.profiles)
        return removed

    def restore_default_profiles(self) -> PolicyProfile:
        self.profiles = build_default_profiles()
        self.active_policy_id = "balanced_default"
        self.policy_engine = SemanticPolicyEngine(self.profiles[self.active_policy_id])
        self.storage.save_policies(self.active_policy_id, self.profiles)
        return self.profiles[self.active_policy_id]

    def reset_test_history(self) -> int:
        """Clears events, batches, and stored review images while preserving policies."""
        return self.storage.reset_history()

    def reset_all_data(self) -> int:
        """Clears all test history AND restores default policy profiles."""
        deleted = self.storage.reset_all()
        self.active_policy_id, self.profiles = self.storage.load_policies()
        self.policy_engine = SemanticPolicyEngine(self.profiles[self.active_policy_id])
        return deleted

    # ── Core Inspection & Enforcement ────────────────────────────────────────

    def inspect_and_enforce(
        self,
        image_bytes: bytes,
        filename: str = "uploaded_image",
        infer_fn: Optional[Callable[[Image.Image], Tuple[str, str]]] = None,
        model_identity: str = "RAM++_SwinLarge_Official",
        request_id: Optional[str] = None,
        batch_id: Optional[str] = None,
        processing_time_ms: Optional[float] = None,
    ) -> Tuple[ImageValidationResult, FirewallResult]:
        """
        Validates input image bytes, runs the provided RAM++ inference callable,
        normalizes returned discrete tags, evaluates against active policy,
        and logs an auditable SecurityEvent.

        Fails closed on validation, inference, or policy evaluation errors.
        """
        t0 = time.perf_counter()
        req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
        now_iso = utc_now_iso()
        profile = self.get_active_profile()

        def _elapsed_ms() -> float:
            if processing_time_ms is not None:
                return float(processing_time_ms)
            return (time.perf_counter() - t0) * 1000.0

        # 1. Validate image before inference
        val_res = validate_image_input(image_bytes=image_bytes, filename=filename)
        if not val_res.valid or val_res.rgb_image is None:
            fw_res = FirewallResult(
                request_id=req_id,
                model_identity=model_identity,
                original_tags=[],
                allowed_tags=[],
                held_tags=[],
                blocked_tags=[],
                released_tags=[],
                final_decision=RequestDecision.ERROR,
                policy_id=profile.policy_id,
                policy_version=profile.version,
                decision_reasons=[f"Input validation rejected image: {val_res.error}"],
                timestamp=now_iso,
                input_hash=val_res.sha256,
                error=val_res.error,
                final_outcome=FinalOutcome.ERROR,
                batch_id=batch_id,
                filename=val_res.filename,
                processing_time_ms=_elapsed_ms(),
            )
            self.logger.log_result(fw_res)
            return val_res, fw_res

        if infer_fn is None:
            err_msg = "No inference function provided to SemanticSecurityFirewall."
            fw_res = FirewallResult(
                request_id=req_id,
                model_identity=model_identity,
                original_tags=[],
                allowed_tags=[],
                held_tags=[],
                blocked_tags=[],
                released_tags=[],
                final_decision=RequestDecision.ERROR,
                policy_id=profile.policy_id,
                policy_version=profile.version,
                decision_reasons=[err_msg],
                timestamp=now_iso,
                input_hash=val_res.sha256,
                error=err_msg,
                final_outcome=FinalOutcome.ERROR,
                batch_id=batch_id,
                filename=val_res.filename,
                processing_time_ms=_elapsed_ms(),
            )
            self.logger.log_result(fw_res)
            return val_res, fw_res

        # 2. Run real RAM++ inference
        try:
            raw_en, _ = infer_fn(val_res.rgb_image)
            original_tags = _normalize_tags(raw_en)
        except Exception as exc:
            err_msg = f"Inference failed (fail-closed): {exc}"
            fw_res = FirewallResult(
                request_id=req_id,
                model_identity=model_identity,
                original_tags=[],
                allowed_tags=[],
                held_tags=[],
                blocked_tags=[],
                released_tags=[],
                final_decision=RequestDecision.ERROR,
                policy_id=profile.policy_id,
                policy_version=profile.version,
                decision_reasons=[err_msg],
                timestamp=now_iso,
                input_hash=val_res.sha256,
                error=str(exc),
                final_outcome=FinalOutcome.ERROR,
                batch_id=batch_id,
                filename=val_res.filename,
                processing_time_ms=_elapsed_ms(),
            )
            self.logger.log_result(fw_res)
            return val_res, fw_res

        # 3. Evaluate tags against active policy (fail-closed on policy error)
        try:
            (
                allowed_tags,
                held_tags,
                blocked_tags,
                released_tags,
                final_decision,
                tag_details,
                reasons,
            ) = self.policy_engine.evaluate_tags(original_tags)
        except Exception as exc:
            err_msg = f"Policy evaluation failed (fail-closed): {exc}"
            fw_res = FirewallResult(
                request_id=req_id,
                model_identity=model_identity,
                original_tags=original_tags,
                allowed_tags=[],
                held_tags=[],
                blocked_tags=[],
                released_tags=[],
                final_decision=RequestDecision.ERROR,
                policy_id=profile.policy_id,
                policy_version=profile.version,
                decision_reasons=[err_msg],
                timestamp=now_iso,
                input_hash=val_res.sha256,
                error=str(exc),
                final_outcome=FinalOutcome.ERROR,
                batch_id=batch_id,
                filename=val_res.filename,
                processing_time_ms=_elapsed_ms(),
            )
            self.logger.log_result(fw_res)
            return val_res, fw_res

        outcome = compute_final_outcome(
            released_tags=released_tags,
            held_tags=held_tags,
            blocked_tags=blocked_tags,
            rejected_tags=[],
            initial_decision=final_decision.value,
            error=None,
        )

        event_id = f"evt-{uuid.uuid4().hex[:12]}"
        image_ref = self.storage.save_review_image(
            event_id,
            rgb_image=val_res.rgb_image,
            raw_bytes=image_bytes,
            image_format=val_res.format,
        )
        tag_reasons = {d.tag: d.reason for d in tag_details}

        fw_res = FirewallResult(
            request_id=req_id,
            event_id=event_id,
            model_identity=model_identity,
            original_tags=original_tags,
            allowed_tags=allowed_tags,
            held_tags=held_tags,
            blocked_tags=blocked_tags,
            released_tags=released_tags,
            final_decision=final_decision,
            policy_id=profile.policy_id,
            policy_version=profile.version,
            decision_reasons=reasons,
            tag_details=tag_details,
            timestamp=now_iso,
            input_hash=val_res.sha256,
            error=None,
            final_outcome=outcome,
            batch_id=batch_id,
            filename=val_res.filename,
            processing_time_ms=_elapsed_ms(),
        )
        self.logger.log_result(fw_res, image_ref=image_ref, tag_reasons=tag_reasons)
        return val_res, fw_res

    # ── Human Review ─────────────────────────────────────────────────────────

    def review_held_tag(
        self,
        event_id: str,
        tag: str,
        approve: bool,
        reason: str = "",
        reviewer: str = "operator",
    ) -> Optional[SecurityEvent]:
        """
        Approves or rejects a held tag on an existing SecurityEvent.

        Original predicted tags and initial policy evaluation (initial_decision,
        initially_allowed_tags, initially_held_tags, initially_blocked_tags)
        are NEVER overwritten.
        """
        norm_tag = str(tag).strip().lower()
        events = self.storage.load_events()
        source_ev = next((e for e in reversed(events) if e.event_id == event_id), None)
        if source_ev is None:
            return None
        latest_events = get_latest_request_events(events)
        target_ev = next((e for e in latest_events if e.request_id == source_ev.request_id), source_ev)
        if norm_tag not in target_ev.held_tags:
            return None

        new_held = [t for t in target_ev.held_tags if t != norm_tag]
        new_blocked = list(target_ev.blocked_tags)
        new_rejected = list(target_ev.rejected_tags)

        if approve:
            action_type = "APPROVE"
            action_decision = "APPROVED_ALLOW"
        else:
            if norm_tag not in new_rejected:
                new_rejected.append(norm_tag)
            if norm_tag not in new_blocked:
                new_blocked.append(norm_tag)
            action_type = "REJECT"
            action_decision = "REJECTED_BLOCK"

        new_outcome = compute_final_outcome(
            released_tags=[],
            held_tags=new_held,
            blocked_tags=new_blocked,
            rejected_tags=new_rejected,
            initial_decision=target_ev.initial_decision,
            error=target_ev.error,
        )

        if new_outcome == FinalOutcome.ALLOWED:
            new_final = RequestDecision.ALLOW.value
            new_released = list(target_ev.original_tags)
        elif new_outcome == FinalOutcome.HELD:
            new_final = RequestDecision.REVIEW_REQUIRED.value
            new_released = []
        elif new_outcome == FinalOutcome.BLOCKED:
            new_final = RequestDecision.BLOCK.value
            new_released = []
        else:
            new_final = RequestDecision.ERROR.value
            new_released = []

        action = HumanReviewAction(
            review_id=f"rev-{uuid.uuid4().hex[:10]}",
            request_id=target_ev.request_id,
            reviewer=str(reviewer or "operator"),
            tag=norm_tag,
            action=action_type,
            original_decision=RuleDecision.HOLD.value,
            final_decision=action_decision,
            reason=reason or ("Approved by operator" if approve else "Rejected by operator"),
            timestamp=utc_now_iso(),
        )
        return self.logger.record_review(
            event_id=event_id,
            action=action,
            released_tags=new_released,
            held_tags=new_held,
            blocked_tags=new_blocked,
            rejected_tags=new_rejected,
            final_decision=new_final,
        )

    # ── Batch Execution & Queries ────────────────────────────────────────────

    def run_zip_batch(
        self,
        zip_bytes: bytes,
        archive_name: str,
        infer_fn: Optional[Callable[[Image.Image], Tuple[str, str]]],
        model_identity: str = "RAM++_SwinLarge_Official",
        max_images: int = 100,
        progress_callback: Optional[Callable[[int, int, int, int, str], None]] = None,
    ) -> Tuple[BatchSummary, List[FirewallResult]]:
        from blue_team.semantic_firewall.batch import execute_zip_batch

        return execute_zip_batch(
            firewall=self,
            zip_bytes=zip_bytes,
            archive_name=archive_name,
            infer_fn=infer_fn,
            model_identity=model_identity,
            max_images=max_images,
            progress_callback=progress_callback,
        )

    def get_batches(self) -> List[BatchSummary]:
        batches = self.storage.load_batches()
        return sorted(
            batches,
            key=lambda b: parse_utc_timestamp(b.created_at_utc),
            reverse=True,
        )

    def get_batch_events(self, batch_id: str) -> List[SecurityEvent]:
        return get_latest_request_events(self.logger.list_events(batch_id_query=batch_id))

    # ── Integration Interfaces (Health & Events) ─────────────────────────────

    def get_health(self) -> FirewallHealth:
        events = self.storage.load_events()
        latest_events = get_latest_request_events(events)
        profile = self.get_active_profile()
        counts = compute_outcome_counts(latest_events)
        return FirewallHealth(
            status="OPERATIONAL",
            active_policy_id=profile.policy_id,
            active_policy_version=profile.version,
            total_requests=len(latest_events),
            allowed_requests=counts[FinalOutcome.ALLOWED.value],
            held_requests=counts[FinalOutcome.HELD.value],
            blocked_requests=counts[FinalOutcome.BLOCKED.value],
            error_requests=counts[FinalOutcome.ERROR.value],
        )

    def get_events(
        self,
        decision_filter: Optional[str] = None,
        initial_decision_filter: Optional[str] = None,
        review_status_filter: Optional[str] = None,
        batch_id_query: Optional[str] = None,
        request_id_query: Optional[str] = None,
        start_iso: Optional[str] = None,
        end_iso: Optional[str] = None,
    ) -> List[SecurityEvent]:
        return self.logger.list_events(
            decision_filter=decision_filter,
            initial_decision_filter=initial_decision_filter,
            review_status_filter=review_status_filter,
            batch_id_query=batch_id_query,
            request_id_query=request_id_query,
            start_iso=start_iso,
            end_iso=end_iso,
        )
