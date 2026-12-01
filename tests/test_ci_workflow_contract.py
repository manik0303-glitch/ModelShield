from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_workflow_defines_contract_and_full_gate_jobs():
    path = ROOT / ".github" / "workflows" / "rampp-security-gate.yml"
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    assert "pull_request" in workflow["on"]
    assert "workflow_dispatch" in workflow["on"]
    paths = workflow["on"]["pull_request"]["paths"]
    assert "model/**" in paths
    assert "evaluation/**" in paths
    assert "ci/**" in paths
    assert "data/test_ram_benchmark/**" in paths
    assert "tests/**" in paths
    assert "requirements-dev.txt" in paths
    assert ".github/workflows/rampp-security-gate.yml" in paths
    assert workflow["permissions"]["contents"] == "read"
    assert "contract" in workflow["jobs"]
    assert "security-gate" in workflow["jobs"]

    contract_runs = "\n".join(
        step.get("run", "") for step in workflow["jobs"]["contract"]["steps"]
    )
    full_job = workflow["jobs"]["security-gate"]
    full_runs = "\n".join(step.get("run", "") for step in full_job["steps"])
    assert "evaluation.ci_gate" in contract_runs
    assert "--dry-run" in contract_runs
    assert "evaluation.ci_gate" in full_runs
    assert "python -m evaluation.ci_gate --config ci/config/rampp_gate.json" in full_runs
    assert "actions/upload-artifact@v4" in str(full_job["steps"])
    assert "continue-on-error" not in full_job
    assert any(step.get("if") == "always()" for step in full_job["steps"])
    assert full_job["needs"] == "contract"
    assert full_job["if"] == "github.event_name == 'workflow_dispatch'"
    assert "modelshield-ram" in full_job["runs-on"]
    assert "vars.MODELSHIELD_RAM_PLUS_ROOT" in full_job["env"]["MODELSHIELD_RAM_PLUS_ROOT"]
    assert "vars.MODELSHIELD_RAM_CANDIDATE_CHECKPOINT" in full_job["env"]["MODELSHIELD_RAM_CANDIDATE_CHECKPOINT"]
