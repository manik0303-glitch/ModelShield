import json

from evaluation.atlas_mapping import ATLAS_REGISTRY
from evaluation.atlas_reporting import (
    build_atlas_evidence,
    export_atlas_report_json,
    export_atlas_report_markdown,
)
from evaluation.regression_gate import (
    EvaluationMetadata,
    EvaluationSnapshot,
    RegressionThresholds,
    evaluate_regression_gate,
    export_gate_report_json,
    export_gate_report_markdown,
)


def _snap(retention=90.0, jaccard=80.0):
    return EvaluationSnapshot(
        metadata=EvaluationMetadata(
            model_name="test",
            dataset_name="fixture",
            num_samples=1,
            epsilon=0.01,
            task_type="ram_tagging",
            evaluation_protocol="ram_adversarial_384_v1",
            extra={
                "model_output_mode": "unmodified_model_output",
                "perturbation_method": "fgsm_pgd_tag_suppression",
                "dataset_sha256": "fixture",
            },
        ),
        metrics={
            "tag_retention_rate": retention,
            "mean_jaccard_similarity": jaccard,
            "semantic_consistency": jaccard,
        },
        trust_flag={"status": "PASS", "passed": 1, "failed": 0, "total": 1},
        gradient_masking={"status": "NO_STRONG_SIGNAL"},
        semantic_consistency={"semantic_consistency": jaccard},
    )


def test_atlas_reports_wrap_existing_gate_without_mutating_it():
    result = evaluate_regression_gate(_snap(), _snap(), RegressionThresholds())
    before = result.to_dict()
    before_json = export_gate_report_json(result)
    before_markdown = export_gate_report_markdown(result)
    atlas = build_atlas_evidence(
        result,
        ATLAS_REGISTRY,
        {
            "executed_tests": ["pgd_tag_suppression", "evasion_goal"],
            "baseline_metrics": _snap().metrics,
            "candidate_metrics": _snap().metrics,
            "baseline_attack_metrics": {
                "pgd": {"retention": 90.0, "jaccard": 80.0}
            },
            "candidate_attack_metrics": {
                "pgd": {"retention": 90.0, "jaccard": 80.0}
            },
        },
    )
    evidence = {"atlas": atlas, "atlas_release": "v2026.09"}
    wrapped = json.loads(export_atlas_report_json(result, evidence))

    assert wrapped["gate"] == json.loads(export_gate_report_json(result))
    assert wrapped["atlas"]["coverage"] == {
        "mapped_tests": 2,
        "total_tests": 2,
        "unmapped": [],
    }
    technique = next(
        item for item in atlas["techniques"] if item["technique_id"] == "AML.T0043.000"
    )
    assert technique["evidence"]["pgd_tag_retention_rate"]["delta"] == (
        result.metric_deltas["tag_retention_rate"].delta
    )
    assert result.to_dict() == before
    assert export_gate_report_json(result) == before_json
    assert export_gate_report_markdown(result) == before_markdown


def test_markdown_preserves_gate_and_adds_atlas_coverage():
    result = evaluate_regression_gate(_snap(), _snap(), RegressionThresholds())
    atlas = build_atlas_evidence(
        result,
        ATLAS_REGISTRY,
        {"executed_tests": ["pgd_tag_suppression"]},
    )
    report = export_atlas_report_markdown(result, {"atlas": atlas})

    assert "Metric Comparison Table" in report
    assert "MITRE ATLAS Coverage" in report
    assert "AML.T0043.000" in report
    assert "Limitations:" in report
