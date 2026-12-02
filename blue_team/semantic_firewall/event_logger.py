"""
Audit Event Logger and Query/Export Utilities for the Semantic Security Firewall.
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from typing import Dict, List, Optional

from blue_team.semantic_firewall.schemas import (
    BatchSummary,
    FinalDispositionRecord,
    FirewallResult,
    HumanReviewAction,
    InitialEvaluationRecord,
    SecurityEvent,
    compute_final_outcome,
)
from blue_team.semantic_firewall.storage import FirewallStorage
from blue_team.semantic_firewall.time_utils import parse_utc_timestamp


class FirewallEventLogger:
    """Creates, queries, updates, and exports auditable firewall security events."""

    def __init__(self, storage: FirewallStorage):
        self.storage = storage

    def log_result(
        self,
        result: FirewallResult,
        image_ref: Optional[str] = None,
        tag_reasons: Optional[Dict[str, str]] = None,
    ) -> SecurityEvent:
        event_id = result.event_id or f"evt-{uuid.uuid4().hex[:12]}"
        result.event_id = event_id
        ts_utc = parse_utc_timestamp(result.timestamp).isoformat()
        outcome = compute_final_outcome(
            released_tags=result.released_tags,
            held_tags=result.held_tags,
            blocked_tags=result.blocked_tags,
            rejected_tags=[],
            initial_decision=result.final_decision.value,
            error=result.error,
        ).value
        result.final_outcome = type(result.final_outcome)(outcome)

        init_eval = InitialEvaluationRecord(
            request_id=result.request_id,
            original_tags=list(result.original_tags),
            initially_allowed_tags=list(result.allowed_tags),
            initially_held_tags=list(result.held_tags),
            initially_blocked_tags=list(result.blocked_tags),
            initial_decision=result.final_decision.value,
            policy_id=result.policy_id,
            policy_version=result.policy_version,
            timestamp_utc=ts_utc,
        )
        final_disp = FinalDispositionRecord(
            released_tags=list(result.released_tags),
            held_tags=list(result.held_tags),
            blocked_tags=list(result.blocked_tags),
            rejected_tags=[],
            final_outcome=outcome,
            completion_timestamp_utc=ts_utc,
        )

        event = SecurityEvent(
            event_id=event_id,
            timestamp=ts_utc,
            request_id=result.request_id,
            model_identity=result.model_identity,
            input_hash=result.input_hash,
            original_tags=list(result.original_tags),
            released_tags=list(result.released_tags),
            held_tags=list(result.held_tags),
            blocked_tags=list(result.blocked_tags),
            policy_id=result.policy_id,
            policy_version=result.policy_version,
            final_decision=result.final_decision.value,
            decision_reasons=list(result.decision_reasons),
            review_actions=[],
            initial_decision=result.final_decision.value,
            initially_allowed_tags=list(result.allowed_tags),
            initially_held_tags=list(result.held_tags),
            initially_blocked_tags=list(result.blocked_tags),
            rejected_tags=[],
            final_outcome=outcome,
            completion_timestamp=ts_utc,
            initial_evaluation=init_eval,
            final_disposition=final_disp,
            batch_id=result.batch_id,
            filename=result.filename,
            image_ref=image_ref,
            tag_reasons=dict(tag_reasons) if tag_reasons else {d.tag: d.reason for d in result.tag_details},
            processing_time_ms=result.processing_time_ms,
            error=result.error,
        )
        self.storage.append_event(event)
        return event

    def record_review(
        self,
        event_id: str,
        action: HumanReviewAction,
        released_tags: List[str],
        held_tags: List[str],
        blocked_tags: List[str],
        rejected_tags: List[str],
        final_decision: str,
    ) -> Optional[SecurityEvent]:
        events = self.storage.load_events()
        # Find the latest event for this event_id or its request_id
        source_ev = next((e for e in reversed(events) if e.event_id == event_id), None)
        if source_ev is None:
            return None

        # Gather all prior events for this request_id to preserve full review_actions history
        req_events = [e for e in events if e.request_id == source_ev.request_id]
        latest_ev = req_events[-1] if req_events else source_ev
        if not action.request_id:
            action.request_id = latest_ev.request_id

        combined_reviews = list(latest_ev.review_actions) + [action]
        combined_approved = list(latest_ev.human_approved_tags)
        if action.action == "APPROVE" and action.tag not in combined_approved:
            combined_approved.append(action.tag)

        new_outcome = compute_final_outcome(
            released_tags=released_tags,
            held_tags=held_tags,
            blocked_tags=blocked_tags,
            rejected_tags=rejected_tags,
            initial_decision=latest_ev.initial_decision,
            error=latest_ev.error,
        ).value

        new_event = SecurityEvent(
            event_id=f"evt-{uuid.uuid4().hex[:12]}",
            timestamp=action.timestamp,
            request_id=latest_ev.request_id,
            model_identity=latest_ev.model_identity,
            input_hash=latest_ev.input_hash,
            original_tags=list(latest_ev.original_tags),
            released_tags=list(released_tags),
            held_tags=list(held_tags),
            blocked_tags=list(blocked_tags),
            policy_id=latest_ev.policy_id,
            policy_version=latest_ev.policy_version,
            final_decision=final_decision,
            decision_reasons=list(latest_ev.decision_reasons),
            review_actions=combined_reviews,
            initial_decision=latest_ev.initial_decision,
            initially_allowed_tags=list(latest_ev.initially_allowed_tags),
            initially_held_tags=list(latest_ev.initially_held_tags),
            initially_blocked_tags=list(latest_ev.initially_blocked_tags),
            human_approved_tags=combined_approved,
            rejected_tags=list(rejected_tags),
            final_outcome=new_outcome,
            completion_timestamp=action.timestamp,
            initial_evaluation=latest_ev.initial_evaluation,
            batch_id=latest_ev.batch_id,
            filename=latest_ev.filename,
            image_ref=latest_ev.image_ref,
            tag_reasons=dict(latest_ev.tag_reasons),
            event_type="HUMAN_REVIEW",
            reviewed_tag=action.tag,
            review_action_type=action.action,
            previous_disposition=latest_ev.final_outcome,
            new_disposition=new_outcome,
            processing_time_ms=latest_ev.processing_time_ms,
            error=latest_ev.error,
        )
        self.storage.append_event(new_event)
        return new_event

    def list_events(
        self,
        decision_filter: Optional[str] = None,
        initial_decision_filter: Optional[str] = None,
        review_status_filter: Optional[str] = None,
        batch_id_query: Optional[str] = None,
        request_id_query: Optional[str] = None,
        start_iso: Optional[str] = None,
        end_iso: Optional[str] = None,
    ) -> List[SecurityEvent]:
        events = self.storage.load_events()
        # Sort strictly chronologically in UTC (newest first)
        events_sorted = sorted(
            events,
            key=lambda e: parse_utc_timestamp(e.timestamp),
            reverse=True,
        )

        dec_norm = (decision_filter or "").strip().upper()
        init_norm = (initial_decision_filter or "").strip().upper()
        rev_norm = (review_status_filter or "").strip().upper()
        batch_norm = (batch_id_query or "").strip().lower()
        req_norm = (request_id_query or "").strip().lower()
        start_dt = parse_utc_timestamp(start_iso) if start_iso else None
        end_dt = parse_utc_timestamp(end_iso) if end_iso else None

        filtered: List[SecurityEvent] = []
        for ev in events_sorted:
            if dec_norm and dec_norm != "ALL":
                if dec_norm in ("ALLOWED", "ALLOW"):
                    if ev.final_outcome != "ALLOWED":
                        continue
                elif dec_norm == "PARTIALLY_ALLOWED":
                    if ev.final_outcome != "PARTIALLY_ALLOWED":
                        continue
                elif dec_norm in ("HELD", "HOLD", "REVIEW_REQUIRED"):
                    if ev.final_outcome != "HELD":
                        continue
                elif dec_norm in ("BLOCKED", "BLOCK"):
                    if ev.final_outcome != "BLOCKED":
                        continue
                elif dec_norm == "ERROR":
                    if ev.final_outcome != "ERROR":
                        continue
                elif ev.final_outcome != dec_norm and ev.final_decision != dec_norm:
                    continue

            if init_norm and init_norm != "ALL":
                if init_norm in ("HOLD", "REVIEW_REQUIRED"):
                    if ev.initial_decision not in ("HOLD", "REVIEW_REQUIRED"):
                        continue
                elif ev.initial_decision != init_norm:
                    continue

            if rev_norm and rev_norm != "ALL":
                if ev.review_status != rev_norm:
                    continue

            if batch_norm:
                if not ev.batch_id or batch_norm not in ev.batch_id.lower():
                    continue

            if req_norm and req_norm not in ev.request_id.lower() and req_norm not in ev.event_id.lower():
                continue

            ev_dt = parse_utc_timestamp(ev.timestamp)
            if start_dt and ev_dt < start_dt:
                continue
            if end_dt and ev_dt > end_dt:
                continue

            filtered.append(ev)
        return filtered

    def export_json(self, events: Optional[List[SecurityEvent]] = None) -> str:
        target = events if events is not None else self.storage.load_events()
        return json.dumps([e.to_dict() for e in target], indent=2)

    def export_csv(self, events: Optional[List[SecurityEvent]] = None) -> str:
        target = events if events is not None else self.storage.load_events()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "event_id",
            "timestamp_utc",
            "completion_timestamp_utc",
            "request_id",
            "batch_id",
            "filename",
            "model_identity",
            "input_hash",
            "policy_id",
            "policy_version",
            "initial_decision",
            "final_outcome",
            "review_status",
            "original_tags",
            "released_tags",
            "held_tags",
            "blocked_tags",
            "rejected_tags",
            "review_actions_summary",
            "review_actions_count",
            "processing_time_ms",
            "decision_reasons",
        ])
        for ev in target:
            review_summary = "; ".join(
                f"{r.action}:{r.tag} by {r.reviewer} @ {r.timestamp}"
                for r in ev.review_actions
            )
            writer.writerow([
                ev.event_id,
                ev.timestamp,
                ev.completion_timestamp,
                ev.request_id,
                ev.batch_id or "",
                ev.filename,
                ev.model_identity,
                ev.input_hash,
                ev.policy_id,
                ev.policy_version,
                ev.initial_decision,
                ev.final_outcome,
                ev.review_status,
                " | ".join(ev.original_tags),
                " | ".join(ev.released_tags),
                " | ".join(ev.held_tags),
                " | ".join(ev.blocked_tags),
                " | ".join(ev.rejected_tags),
                review_summary,
                len(ev.review_actions),
                f"{ev.processing_time_ms:.1f}" if ev.processing_time_ms is not None else "",
                "; ".join(ev.decision_reasons),
            ])
        return buf.getvalue()

    def export_batch_json(self, batch: BatchSummary, events: List[SecurityEvent]) -> str:
        payload: Dict[str, object] = {
            "batch": batch.to_dict(),
            "events": [e.to_dict() for e in events],
        }
        return json.dumps(payload, indent=2)

    def export_batch_csv(self, batch: BatchSummary, events: List[SecurityEvent]) -> str:
        return self.export_csv(events)
