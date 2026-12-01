"""ATLAS evidence construction and additive gate report wrappers."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping

from evaluation.atlas_mapping import AtlasMapping, ATLAS_REGISTRY
from evaluation.regression_gate import (
    RegressionGateResult,
    export_gate_report_json,
    export_gate_report_markdown,
)


def _mapping_for(key: str, mappings: Any) -> AtlasMapping:
    if isinstance(mappings, Mapping):
        try:
            return mappings[key]
        except KeyError as exc:
            raise ValueError(f"No ATLAS mapping supplied for executed test {key!r}.") from exc
    for mapping in mappings:
        if mapping.test_key == key:
            return mapping
    raise ValueError(f"No ATLAS mapping supplied for executed test {key!r}.")


def build_atlas_evidence(
    gate_result: RegressionGateResult,
    mappings: Any = None,
    run_context: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build per-technique evidence without mutating the gate result."""
    context = dict(run_context or {})
    registry = ATLAS_REGISTRY if mappings is None else mappings
    executed = list(context.get("executed_tests", ()))
    statuses = context.get("test_statuses", {})
    baseline = context.get("baseline_metrics", {})
    candidate = context.get("candidate_metrics", {})
    baseline_attacks = context.get("baseline_attack_metrics", {})
    candidate_attacks = context.get("candidate_attack_metrics", {})
    thresholds = context.get("thresholds")
    deltas = gate_result.metric_deltas
    techniques: Dict[str, Dict[str, Any]] = {}
    unmapped = []

    for test_key in dict.fromkeys(executed + list(statuses)):
        try:
            mapping = _mapping_for(test_key, registry)
        except ValueError:
            if test_key in executed:
                unmapped.append(test_key)
            continue

        evidence: Dict[str, Any] = {}
        evidence_statuses = []
        for evidence_key in mapping.evidence_keys:
            attack_name = (
                "fgsm" if evidence_key.startswith("fgsm_")
                else "pgd" if evidence_key.startswith("pgd_")
                else None
            )
            if attack_name:
                metric_name = evidence_key[len(attack_name) + 1 :]
                raw_metric = (
                    "retention" if metric_name == "tag_retention_rate"
                    else "jaccard" if metric_name == "mean_jaccard_similarity"
                    else metric_name
                )
                base_value = baseline_attacks.get(attack_name, {}).get(raw_metric)
                candidate_value = candidate_attacks.get(attack_name, {}).get(raw_metric)
                if isinstance(base_value, (int, float)) and isinstance(candidate_value, (int, float)):
                    delta_value = float(candidate_value) - float(base_value)
                    failure_limit = (
                        getattr(thresholds, "max_jaccard_drop", 5.0)
                        if raw_metric == "jaccard"
                        else getattr(thresholds, "max_tag_retention_drop", 5.0)
                    )
                    warning_limit = (
                        getattr(thresholds, "warn_jaccard_drop", 2.0)
                        if raw_metric == "jaccard"
                        else getattr(thresholds, "warn_tag_retention_drop", 2.0)
                    )
                    degradation = -delta_value
                    status = (
                        "FAIL" if degradation > failure_limit
                        else "WARN" if degradation > warning_limit
                        else "OK"
                    )
                    evidence[evidence_key] = {
                        "baseline": round(float(base_value), 4),
                        "candidate": round(float(candidate_value), 4),
                        "delta": round(delta_value, 4),
                        "status": status,
                    }
                    evidence_statuses.append(status)
                    continue
            delta = deltas.get(evidence_key)
            if delta is not None:
                status = delta.status.value
                evidence[evidence_key] = {
                    "baseline": round(float(delta.baseline_value), 4),
                    "candidate": round(float(delta.candidate_value), 4),
                    "delta": round(float(delta.delta), 4),
                    "status": status,
                }
                evidence_statuses.append(status)
            elif evidence_key in candidate or evidence_key in baseline:
                b_value = baseline.get(evidence_key)
                c_value = candidate.get(evidence_key)
                item: Dict[str, Any] = {"baseline": b_value, "candidate": c_value}
                if isinstance(b_value, (int, float)) and isinstance(c_value, (int, float)):
                    item["delta"] = round(float(c_value) - float(b_value), 4)
                evidence[evidence_key] = item
            elif evidence_key in context:
                evidence[evidence_key] = context[evidence_key]

        explicit_status = statuses.get(test_key)
        if explicit_status:
            status = str(explicit_status).upper()
        elif evidence_statuses:
            status = (
                "FAIL"
                if "FAIL" in evidence_statuses
                else "WARN"
                if "WARN" in evidence_statuses
                else "PASS"
            )
        else:
            status = "NOT_RUN"
        technique = techniques.setdefault(
            mapping.technique_id,
            {
                "technique_id": mapping.technique_id,
                "technique_name": mapping.technique_name,
                "parent_id": mapping.parent_id,
                "role": mapping.role,
                "tests": [],
                "status": "NOT_RUN",
                "evidence": {},
                "interpretation": mapping.description,
                "limitations": mapping.limitations,
            },
        )
        if test_key not in technique["tests"]:
            technique["tests"].append(test_key)
        technique["evidence"].update(evidence)
        current = technique["status"]
        if status == "FAIL" or (status == "WARN" and current not in ("FAIL",)):
            technique["status"] = status
        elif status == "PASS" and current == "NOT_RUN":
            technique["status"] = "PASS"
        elif status not in ("PASS", "WARN", "FAIL", "NOT_RUN"):
            technique["status"] = "NOT_RUN"

    mapped_tests = sum(
        1 for key in executed
        if any(key in item["tests"] for item in techniques.values())
    )
    return {
        "coverage": {
            "mapped_tests": mapped_tests,
            "total_tests": len(executed),
            "unmapped": sorted(unmapped),
        },
        "techniques": list(techniques.values()),
        "mitigations": [
            {
                "name": "Input quantization",
                "status": "NOT_RUN",
                "note": "The defense lab is not wired into this CI run.",
            }
        ],
    }


def export_atlas_report_json(
    gate_result: RegressionGateResult, evidence: Mapping[str, Any]
) -> str:
    """Wrap the unchanged gate JSON with ATLAS evidence and a top-level verdict."""
    gate = json.loads(export_gate_report_json(gate_result))
    atlas = evidence.get("atlas", evidence)
    verdict = evidence.get("verdict", {})
    payload = {
        "schema_version": evidence.get("schema_version", "1.0"),
        "generated_at": evidence.get("generated_at"),
        "tool": evidence.get("tool", {"name": "ModelShield RAM++ CI Gate", "version": "1.0.0"}),
        "atlas_release": evidence.get("atlas_release"),
        "run": evidence.get("run", {}),
        "config": evidence.get("config", {}),
        "baseline": evidence.get("baseline", {}),
        "candidate": evidence.get("candidate", {}),
        "gate": gate,
        "atlas": atlas,
        "verdict": verdict
        or {"gate": gate_result.verdict.value, "exit_code": 1 if gate_result.verdict.value == "FAIL" else 0},
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def export_atlas_report_markdown(
    gate_result: RegressionGateResult, evidence: Mapping[str, Any]
) -> str:
    """Append an ATLAS coverage section to the unchanged gate Markdown export."""
    atlas = evidence.get("atlas", evidence)
    lines = [
        export_gate_report_markdown(gate_result).rstrip(),
        "",
        "## MITRE ATLAS Coverage",
        "",
        f"- **Run status:** {evidence.get('run', {}).get('status', 'UNKNOWN')}",
        f"- **Evaluation mode:** {evidence.get('run', {}).get('mode', 'UNKNOWN')}",
        f"- **Coverage:** {atlas.get('coverage', {}).get('mapped_tests', 0)}/"
        f"{atlas.get('coverage', {}).get('total_tests', 0)} executed tests mapped.",
    ]
    run_mode = evidence.get("run", {}).get("mode")
    run_status = evidence.get("run", {}).get("status")
    if run_status == "NOT_RUN":
        lines.append("- No attacks were executed; this report claims no adversarial coverage.")
    elif run_mode == "legacy_noise":
        lines.append("- Legacy random-noise stability was measured; adversarial techniques are not claimed.")
    elif run_mode == "adversarial_fgsm_pgd":
        lines.append(
            "- This run executed FGSM/PGD attacks. The legacy random-noise note above "
            "describes the existing UI pipeline, not this CI run."
        )
    unmapped = atlas.get("coverage", {}).get("unmapped", [])
    if unmapped:
        lines.append(f"- **Unmapped tests:** {', '.join(unmapped)}")
    lines.extend(
        [
            "",
            "| Technique | Role | Tests | Status | Evidence |",
            "|---|---|---|---|---|",
        ]
    )
    for technique in atlas.get("techniques", []):
        evidence_names = ", ".join(f"`{key}`" for key in technique.get("evidence", {})) or "None"
        lines.append(
            f"| `{technique['technique_id']}` {technique['technique_name']} | "
            f"{technique['role']} | {', '.join(technique['tests'])} | "
            f"{technique['status']} | {evidence_names} |"
        )
        lines.append(f"\n> {technique['interpretation']} Limitations: {technique['limitations']}")
    lines.extend(["", "### Mitigations", ""])
    for mitigation in atlas.get("mitigations", []):
        lines.append(
            f"- **{mitigation['name']}**: "
            f"{mitigation['status']} - {mitigation['note']}"
        )
    return "\n".join(lines).rstrip() + "\n"
