"""
Configurable Tag-Level Policy Engine for the Semantic Security Firewall.

Precedence:
  BLOCK > HOLD > ALLOW

A policy decision reflects configured organizational rules, not proof of an attack.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from blue_team.semantic_firewall.schemas import (
    PolicyProfile,
    PolicyRule,
    RequestDecision,
    RuleDecision,
    TagDecisionDetail,
)
from blue_team.semantic_firewall.time_utils import utc_now_iso

# Precedence rank: higher value wins on conflict
DECISION_PRECEDENCE: Dict[RuleDecision, int] = {
    RuleDecision.ALLOW: 1,
    RuleDecision.HOLD: 2,
    RuleDecision.BLOCK: 3,
}


def build_default_profiles() -> Dict[str, PolicyProfile]:
    """Returns the built-in default policy profiles."""
    now = utc_now_iso()
    balanced_rules = {
        "weapon": PolicyRule("weapon", RuleDecision.BLOCK, "Configured policy restricts weapon tags", now),
        "gun": PolicyRule("gun", RuleDecision.BLOCK, "Configured policy restricts firearm tags", now),
        "knife": PolicyRule("knife", RuleDecision.HOLD, "Held for human context verification", now),
        "smoke": PolicyRule("smoke", RuleDecision.HOLD, "Held for safety review", now),
        "fire": PolicyRule("fire", RuleDecision.HOLD, "Held for safety review", now),
    }
    strict_rules = {
        **balanced_rules,
        "knife": PolicyRule("knife", RuleDecision.BLOCK, "Strict profile blocks bladed object tags", now),
        "military": PolicyRule("military", RuleDecision.HOLD, "Held under strict review policy", now),
    }
    permissive_rules = {
        "weapon": PolicyRule("weapon", RuleDecision.HOLD, "Held for operator confirmation", now),
    }
    return {
        "balanced_default": PolicyProfile(
            policy_id="balanced_default",
            version="1.0.0",
            name="Balanced Default",
            description="Releases standard tags; holds sensitive context tags for review; blocks restricted tags.",
            rules=balanced_rules,
            default_decision=RuleDecision.ALLOW,
            block_request_on_blocked_tag=True,
        ),
        "strict_review": PolicyProfile(
            policy_id="strict_review",
            version="1.0.0",
            name="Strict Review",
            description="Stricter blocking and human-review thresholds for high-assurance deployments.",
            rules=strict_rules,
            default_decision=RuleDecision.ALLOW,
            block_request_on_blocked_tag=True,
        ),
        "permissive_audit": PolicyProfile(
            policy_id="permissive_audit",
            version="1.0.0",
            name="Permissive Audit",
            description="Allows most tags while holding only explicitly flagged tags for review.",
            rules=permissive_rules,
            default_decision=RuleDecision.ALLOW,
            block_request_on_blocked_tag=False,
        ),
    }


def resolve_conflicting_decisions(decisions: Iterable[RuleDecision]) -> RuleDecision:
    """Resolves multiple rule decisions using strict precedence: BLOCK > HOLD > ALLOW."""
    best = RuleDecision.ALLOW
    best_rank = 0
    for d in decisions:
        rank = DECISION_PRECEDENCE.get(d, 0)
        if rank > best_rank:
            best = d
            best_rank = rank
    return best


class SemanticPolicyEngine:
    """Evaluates normalized discrete tags against a PolicyProfile."""

    def __init__(self, profile: PolicyProfile):
        if profile is None:
            raise ValueError("PolicyProfile cannot be None.")
        self.profile = profile

    def set_rule(self, tag: str, decision: RuleDecision, reason: str = "") -> PolicyRule:
        norm_tag = str(tag).strip().lower()
        if not norm_tag:
            raise ValueError("Rule tag cannot be empty.")
        now = utc_now_iso()
        existing = self.profile.rules.get(norm_tag)
        if existing is not None:
            # Apply precedence if an identical tag already has a stricter rule?
            # Explicit set_rule updates the rule, while conflict resolution handles multi-source merges.
            pass
        rule = PolicyRule(
            tag=norm_tag,
            decision=decision,
            reason=reason or f"Configured {decision.value} rule for '{norm_tag}'",
            updated_at=now,
        )
        self.profile.rules[norm_tag] = rule
        return rule

    def remove_rule(self, tag: str) -> bool:
        norm_tag = str(tag).strip().lower()
        return self.profile.rules.pop(norm_tag, None) is not None

    def evaluate_tags(
        self,
        tags: List[str],
        override_rules: Dict[str, List[PolicyRule]] | None = None,
    ) -> Tuple[
        List[str],
        List[str],
        List[str],
        List[str],
        RequestDecision,
        List[TagDecisionDetail],
        List[str],
    ]:
        """
        Evaluates a list of normalized tags against the active policy.

        Returns:
            (allowed_tags, held_tags, blocked_tags, released_tags,
             final_decision, tag_details, decision_reasons)
        """
        allowed_tags: List[str] = []
        held_tags: List[str] = []
        blocked_tags: List[str] = []
        tag_details: List[TagDecisionDetail] = []
        reasons: List[str] = []

        if not tags:
            reasons.append("Model returned no tags; nothing to withhold under configured policy.")
            return [], [], [], [], RequestDecision.ALLOW, [], reasons

        for raw_tag in tags:
            tag = str(raw_tag).strip().lower()
            if not tag:
                continue

            candidates: List[PolicyRule] = []
            if tag in self.profile.rules:
                candidates.append(self.profile.rules[tag])
            if override_rules and tag in override_rules:
                candidates.extend(override_rules[tag])

            if candidates:
                winning_decision = resolve_conflicting_decisions(c.decision for c in candidates)
                # Pick reason from the highest-precedence matching rule
                winning_rule = next(c for c in candidates if c.decision == winning_decision)
                rule_source = f"{self.profile.policy_id}:{tag}"
                reason = winning_rule.reason or f"Matched policy rule ({winning_decision.value})"
            else:
                winning_decision = self.profile.default_decision
                rule_source = f"{self.profile.policy_id}:default"
                reason = f"Default policy decision ({winning_decision.value})"

            detail = TagDecisionDetail(
                tag=tag,
                decision=winning_decision,
                rule_source=rule_source,
                reason=reason,
            )
            tag_details.append(detail)

            if winning_decision == RuleDecision.BLOCK:
                blocked_tags.append(tag)
                reasons.append(f"Blocked '{tag}': {reason}")
            elif winning_decision == RuleDecision.HOLD:
                held_tags.append(tag)
                reasons.append(f"Held '{tag}' for human review: {reason}")
            else:
                allowed_tags.append(tag)

        # Image-level decision (strict BLOCK > HOLD > ALLOW, no partial release)
        if blocked_tags:
            final_decision = RequestDecision.BLOCK
            released_tags: List[str] = []
            reasons.append(
                f"Image blocked by policy '{self.profile.name}' ({len(blocked_tags)} blocked tag(s); 0 tags released)."
            )
        elif held_tags:
            final_decision = RequestDecision.REVIEW_REQUIRED
            released_tags = []
            reasons.append(
                f"Image held for human review: {len(held_tags)} held tag(s); "
                f"{len(allowed_tags)} allowed tag(s) withheld until approval."
            )
        else:
            final_decision = RequestDecision.ALLOW
            released_tags = list(allowed_tags)
            reasons.append(f"All {len(allowed_tags)} tag(s) allowed by policy '{self.profile.name}'.")

        return (
            allowed_tags,
            held_tags,
            blocked_tags,
            released_tags,
            final_decision,
            tag_details,
            reasons,
        )
