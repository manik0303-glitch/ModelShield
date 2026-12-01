"""
ModelShield Adaptive Red-Team Orchestrator - REST API
Provides endpoints to initiate runs, inspect progress, retrieve evidence, and query the copilot.
"""
import json
import os
from typing import Any, Dict, List, Optional

try:
    from fastapi import APIRouter, HTTPException, Query
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


if FASTAPI_AVAILABLE:
    router = APIRouter(prefix="/api/red-team", tags=["Adaptive Red-Team Orchestrator"])

    class RunRequest(BaseModel):
        sample_size: int = Field(default=32, ge=4, le=128)
        max_budget: int = Field(default=5, ge=2, le=10)
        epsilon: float = Field(default=8 / 255, gt=0.0, le=0.5)
        pgd_steps: int = Field(default=10, ge=1, le=50)
        pgd_alpha: float = Field(default=2 / 255, gt=0.0, le=0.5)
        quantization_levels: int = Field(default=16, ge=2, le=256)

    class CopilotInquiryRequest(BaseModel):
        run_id: str
        query: str

    @router.get("/health")
    def health_check():
        return {"status": "ok", "service": "ModelShield Red-Team Orchestrator"}

    @router.get("/runs")
    def list_runs(results_dir: str = "results/runs") -> List[Dict[str, Any]]:
        if not os.path.exists(results_dir):
            return []
        runs = []
        for fname in sorted(os.listdir(results_dir), reverse=True):
            if fname.endswith(".json"):
                fpath = os.path.join(results_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    assessment = data.get("final_assessment") or {}
                    ram_mode = data.get("ram_mode", False)
                    legacy_ram = ram_mode and "worst_tag_preservation_rate" not in assessment
                    runs.append({
                        "run_id": data.get("run_id"),
                        "model_name": data.get("model_name"),
                        "status": assessment.get("overall_status"),
                        "clean_accuracy": None if ram_mode else assessment.get("clean_accuracy"),
                        "max_asr": None if ram_mode else assessment.get("max_attack_success_rate"),
                        "worst_tag_preservation_rate": assessment.get("worst_tag_preservation_rate") if ram_mode else None,
                        "max_tag_loss_rate": assessment.get("max_tag_loss_rate") if ram_mode else None,
                        "legacy_metric_warning": (
                            "Legacy RAM++ accuracy/ASR fields may represent tag retention/loss and include placeholders; inspect the original audit."
                            if legacy_ram else None
                        ),
                        "budget_consumed": assessment.get("budget_consumed"),
                        "timestamp": assessment.get("timestamp"),
                    })
                except Exception:
                    continue
        return runs

    @router.get("/runs/{run_id}")
    def get_run(run_id: str, results_dir: str = "results/runs") -> Dict[str, Any]:
        fpath = os.path.join(results_dir, f"{run_id}.json")
        if not os.path.exists(fpath):
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("ram_mode") and "worst_tag_preservation_rate" not in (data.get("final_assessment") or {}):
            data["legacy_metric_warning"] = (
                "Legacy RAM++ accuracy/ASR fields may represent tag retention/loss and include placeholders, not ground-truth metrics."
            )
        return data

    @router.get("/runs/{run_id}/assessment")
    def get_run_assessment(run_id: str, results_dir: str = "results/runs") -> Dict[str, Any]:
        run_data = get_run(run_id, results_dir)
        assessment = run_data.get("final_assessment")
        if not assessment:
            raise HTTPException(status_code=404, detail="Assessment not available for this run.")
        if run_data.get("legacy_metric_warning"):
            return {**assessment, "legacy_metric_warning": run_data["legacy_metric_warning"]}
        return assessment

    @router.get("/runs/{run_id}/decisions")
    def get_run_decisions(run_id: str, results_dir: str = "results/runs") -> List[Dict[str, Any]]:
        run_data = get_run(run_id, results_dir)
        return run_data.get("decisions", [])

    @router.post("/copilot/inquire")
    def copilot_inquire(req: CopilotInquiryRequest, results_dir: str = "results/runs") -> Dict[str, str]:
        from orchestrator.copilot import InvestigationCopilot
        run_data = get_run(req.run_id, results_dir)
        copilot = InvestigationCopilot(run_data)
        answer = copilot.answer_inquiry(req.query)
        return {"run_id": req.run_id, "query": req.query, "answer": answer}

