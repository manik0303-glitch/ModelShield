"""Static MITRE ATLAS mappings for the RAM++ CI gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Literal, Mapping, Optional, Tuple

ATLAS_RELEASE = "v2026.09"

MappingRole = Literal[
    "simulated_technique", "observed_goal", "integrity_context", "mitigation"
]


class AtlasMappingError(ValueError):
    """Raised when an ATLAS registry or requested mapping is invalid."""


@dataclass(frozen=True)
class AtlasMapping:
    test_key: str
    technique_id: str
    technique_name: str
    parent_id: Optional[str]
    role: MappingRole
    evidence_keys: Tuple[str, ...]
    description: str
    limitations: str


ATLAS_REGISTRY: Dict[str, AtlasMapping] = {
    mapping.test_key: mapping
    for mapping in (
        AtlasMapping(
            "fgsm_tag_suppression",
            "AML.T0043.000",
            "White-Box Optimization",
            "AML.T0043",
            "simulated_technique",
            ("fgsm_tag_retention_rate", "fgsm_mean_jaccard_similarity"),
            "Tests tag suppression using a one-step, gradient-based pixel-space attack.",
            "A small fixed benchmark does not establish general model robustness.",
        ),
        AtlasMapping(
            "pgd_tag_suppression",
            "AML.T0043.000",
            "White-Box Optimization",
            "AML.T0043",
            "simulated_technique",
            ("pgd_tag_retention_rate", "pgd_mean_jaccard_similarity"),
            "Tests iterative tag suppression using projected gradient steps.",
            "A small fixed benchmark does not establish general model robustness.",
        ),
        AtlasMapping(
            "evasion_goal",
            "AML.T0015",
            "Evade AI Model",
            None,
            "observed_goal",
            ("tags_lost_per_image", "semantic_consistency"),
            "Measures whether adversarial inputs alter predicted tags.",
            "Observed changes are limited to the configured images and attack budget.",
        ),
        AtlasMapping(
            "checkpoint_provenance",
            "AML.T0010",
            "Supply Chain Compromise",
            None,
            "integrity_context",
            ("checkpoint_sha256", "dataset_sha256"),
            "Records checkpoint and benchmark content fingerprints.",
            "Hashes establish file identity, not the trustworthiness of a publisher.",
        ),
        AtlasMapping(
            "model_integrity",
            "AML.T0018",
            "Manipulate AI Model",
            None,
            "integrity_context",
            ("trust_flag", "provenance_warnings"),
            "Reports model and perturbation integrity checks.",
            "Integrity checks do not prove the absence of all model manipulation.",
        ),
        AtlasMapping(
            "adaptive_eot_bpda",
            "AML.T0043.000",
            "White-Box Optimization",
            "AML.T0043",
            "simulated_technique",
            ("adaptive_attack_success_rate",),
            "Reserved mapping for future adaptive EOT/BPDA evaluation.",
            "This test is not implemented and must remain NOT_RUN.",
        ),
    )
}

REQUIRED_TEST_KEYS = frozenset(
    {
        "fgsm_tag_suppression",
        "pgd_tag_suppression",
        "evasion_goal",
        "checkpoint_provenance",
        "model_integrity",
    }
)
_TECHNIQUE_ID = re.compile(r"^AML\.T\d{4}(?:\.\d{3})?$")


def get_mapping(test_key: str) -> AtlasMapping:
    """Return the mapping for a known test key."""
    try:
        return ATLAS_REGISTRY[test_key]
    except KeyError as exc:
        raise AtlasMappingError(f"Unknown ATLAS test key: {test_key!r}") from exc


def validate_atlas_registry(
    registry: Optional[Mapping[str, AtlasMapping]] = None,
    required_test_keys: Optional[Tuple[str, ...] | frozenset[str]] = None,
) -> bool:
    """Validate identifiers, evidence, registry keys, and required coverage."""
    active_registry = ATLAS_REGISTRY if registry is None else registry
    required = REQUIRED_TEST_KEYS if required_test_keys is None else set(required_test_keys)
    missing = sorted(required.difference(active_registry))
    if missing:
        raise AtlasMappingError(f"Required ATLAS test keys are missing: {', '.join(missing)}")

    for key, mapping in active_registry.items():
        if not isinstance(mapping, AtlasMapping):
            raise AtlasMappingError(f"Mapping for {key!r} must be an AtlasMapping.")
        if key != mapping.test_key:
            raise AtlasMappingError(
                f"Registry key {key!r} does not match mapping test_key {mapping.test_key!r}."
            )
        if not _TECHNIQUE_ID.fullmatch(mapping.technique_id):
            raise AtlasMappingError(
                f"Malformed ATLAS technique ID {mapping.technique_id!r} for {key!r}."
            )
        if mapping.parent_id is not None and not _TECHNIQUE_ID.fullmatch(mapping.parent_id):
            raise AtlasMappingError(
                f"Malformed ATLAS parent ID {mapping.parent_id!r} for {key!r}."
            )
        if mapping.role not in (
            "simulated_technique",
            "observed_goal",
            "integrity_context",
            "mitigation",
        ):
            raise AtlasMappingError(f"Invalid ATLAS role {mapping.role!r} for {key!r}.")
        if not mapping.evidence_keys:
            raise AtlasMappingError(f"Mapping for {key!r} has no evidence keys.")
        if not mapping.description.strip() or not mapping.limitations.strip():
            raise AtlasMappingError(
                f"Mapping for {key!r} must include a description and limitations."
            )
    return True


validate_atlas_registry()
