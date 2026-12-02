"""Headless CI/CD Admission Gate CLI for ModelShield Blue Team."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from blue_team.gateway import AdmissionGateway, PassportLifecycleError
from blue_team.models import AdmissionVerdict
from blue_team.store import BlueTeamStore


def run_headless_admission_gate(
    *,
    store_dir: Optional[str | Path] = None,
    model_id: Optional[str] = None,
    checkpoint_path: Optional[str | Path] = None,
    model_name: str = "RAM++ Swin-L",
    version: str = "1.0.0",
    provenance_source: str = "ci-pipeline",
    ci_evidence_path: Optional[str | Path] = None,
    baseline_snapshot_path: Optional[str | Path] = None,
    baseline_provenance_path: Optional[str | Path] = None,
    red_team_run_path: Optional[str | Path] = None,
    policy_id: Optional[str] = None,
    issue_if_eligible: bool = False,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute headless Zero-Trust admission gating.

    Returns dict with keys: ``exit_code`` (0=ADMIT, 1=DENY/QUARANTINE, 2=ERROR),
    ``verdict``, ``decision``, ``policy_evaluation``, ``passport_id``, ``report_paths``.
    """
    store = BlueTeamStore(store_dir=store_dir)
    gateway = AdmissionGateway(store=store)

    if model_id:
        model = store.get_model(model_id)
        if model is None:
            raise KeyError(f"Registered model_id '{model_id}' not found in {store.store_dir}.")
    elif checkpoint_path:
        ckpt = Path(checkpoint_path).expanduser().resolve()
        matches = store.find_models_by_checkpoint_path(ckpt)
        if matches:
            model = matches[0]
        else:
            model = gateway.register_model(
                name=model_name,
                version=version,
                checkpoint_path=ckpt,
                provenance={"source": provenance_source, "channel": "ci_gate"},
                actor="ci_admission_gate",
            )
    else:
        raise ValueError("Provide either --model-id or --checkpoint.")

    if ci_evidence_path:
        gateway.bind_ci_gate_file(model.model_id, ci_evidence_path, actor="ci_admission_gate")
    if baseline_snapshot_path and baseline_provenance_path:
        gateway.bind_baseline_provenance_files(
            model.model_id,
            baseline_snapshot_path,
            baseline_provenance_path,
            actor="ci_admission_gate",
        )
    if red_team_run_path:
        gateway.bind_red_team_run(model.model_id, red_team_run_path, actor="ci_admission_gate")

    evaluation = gateway.evaluate_policy(model.model_id, policy_id=policy_id, verify_disk_integrity=True)

    if issue_if_eligible and evaluation.eligible_for_passport:
        try:
            gateway.issue_passport(model.model_id, policy_id=policy_id, actor="ci_admission_gate")
        except PassportLifecycleError:
            pass

    decision = gateway.authorize_inference(
        model_id=model.model_id,
        operation="ci_deployment_admission",
        actor="ci_admission_gate",
    )

    exit_code = 0 if decision.allowed and decision.verdict == AdmissionVerdict.ADMIT.value else 1
    result_payload = {
        "schema_version": "1.0",
        "exit_code": exit_code,
        "verdict": decision.verdict,
        "allowed": decision.allowed,
        "decision": decision.to_dict(),
        "policy_evaluation": evaluation.to_dict(),
        "integration_context": gateway.get_admission_context(model.model_id),
    }

    report_paths: Dict[str, str] = {}
    if output_dir:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        json_file = out / "blue_team_admission_report.json"
        md_file = out / "blue_team_admission_report.md"
        json_file.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        lines = [
            "# ModelShield Blue Team Admission Gate Report",
            "",
            f"- **Verdict:** `{decision.verdict}` (allowed={decision.allowed}, exit_code={exit_code})",
            f"- **Model:** `{model.model_id}` ({model.name} v{model.version})",
            f"- **SHA-256:** `{model.sha256}`",
            f"- **Passport:** `{decision.passport_id or 'NONE'}` ({decision.passport_status or 'N/A'})",
            f"- **Reason:** {decision.reason}",
            "",
            "## Pipeline Checkpoints",
            "",
            "| Stage | Status | Detail |",
            "|---|---|---|",
        ]
        for stg in evaluation.stages:
            lines.append(f"| {stg.label} | `{stg.status}` | {stg.detail} |")
        md_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report_paths = {"json": str(json_file), "markdown": str(md_file)}

    result_payload["report_paths"] = report_paths
    return result_payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ModelShield Blue Team Headless CI Admission Gate")
    parser.add_argument("--store-dir", help="Blue Team persistent store directory.")
    parser.add_argument("--model-id", help="Registered model ID to evaluate and admit.")
    parser.add_argument("--checkpoint", help="Checkpoint file path to register/verify.")
    parser.add_argument("--model-name", default="RAM++ Swin-L", help="Model name when registering via --checkpoint.")
    parser.add_argument("--version", default="1.0.0", help="Model version when registering via --checkpoint.")
    parser.add_argument("--provenance-source", default="ci-pipeline", help="Provenance source label.")
    parser.add_argument("--ci-evidence", help="Path to rampp_gate_evidence.json.")
    parser.add_argument("--baseline-snapshot", help="Path to baseline snapshot JSON.")
    parser.add_argument("--baseline-provenance", help="Path to baseline provenance JSON.")
    parser.add_argument("--red-team-run", help="Path to Red-Team Orchestrator run JSON.")
    parser.add_argument("--policy-id", help="Admission policy ID.")
    parser.add_argument(
        "--issue-if-eligible",
        action="store_true",
        help="Automatically issue a Security Passport if all policy checkpoints pass.",
    )
    parser.add_argument("--output-dir", help="Directory to write JSON/Markdown admission gate reports.")
    args = parser.parse_args(argv)

    try:
        res = run_headless_admission_gate(
            store_dir=args.store_dir,
            model_id=args.model_id,
            checkpoint_path=args.checkpoint,
            model_name=args.model_name,
            version=args.version,
            provenance_source=args.provenance_source,
            ci_evidence_path=args.ci_evidence,
            baseline_snapshot_path=args.baseline_snapshot,
            baseline_provenance_path=args.baseline_provenance,
            red_team_run_path=args.red_team_run,
            policy_id=args.policy_id,
            issue_if_eligible=args.issue_if_eligible,
            output_dir=args.output_dir,
        )
        print(f"{res['verdict']}: {res['decision']['reason']}")
        return int(res["exit_code"])
    except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
        print(f"ModelShield Blue Team Admission Gate error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ModelShield Blue Team Admission Gate unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
