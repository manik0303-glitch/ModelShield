"""FastAPI REST endpoints for the ModelShield Blue Team Security Passport & Admission Gateway."""

from __future__ import annotations

from typing import Any, Dict, Optional

try:
    from fastapi import APIRouter, HTTPException
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from blue_team.enforcement import get_gateway
from blue_team.gateway import AdmissionDeniedError, PassportLifecycleError

if FASTAPI_AVAILABLE:
    router = APIRouter(prefix="/api/blue-team/gateway", tags=["Blue Team Security Passport & Admission Gateway"])
else:
    router = None


if FASTAPI_AVAILABLE:
    class RegisterModelRequest(BaseModel):
        model_id: Optional[str] = None
        name: str
        version: str = "1.0.0"
        architecture: str = "ram_plus_swin_large"
        checkpoint_path: str
        provenance: Dict[str, Any] = Field(default_factory=dict)
        config: Dict[str, Any] = Field(default_factory=dict)
        actor: str = "api_operator"


    class RevokeRequest(BaseModel):
        reason: str
        actor: str = "api_security_officer"


    class QuarantineRequest(BaseModel):
        reason: str
        actor: str = "api_security_officer"


    class ReviewRequest(BaseModel):
        reviewer: str
        review_notes: str
        issue_new_passport: bool = True


    class AuthorizeRequest(BaseModel):
        model_id: Optional[str] = None
        checkpoint_path: Optional[str] = None
        operation: str = "api_inference"
        actor: str = "api_client"


    @router.get("/health")
    def gateway_health():
        gw = get_gateway()
        return {
            "status": "ok",
            "service": "ModelShield Blue Team Admission Gateway",
            "registered_models": len(gw.store.list_models()),
            "passports": len(gw.store.list_passports()),
            "audit_events": len(gw.store.list_events()),
        }


    @router.get("/models")
    def list_models():
        return [m.to_dict() for m in get_gateway().store.list_models()]


    @router.post("/models/register")
    def register_model(req: RegisterModelRequest):
        try:
            rec = get_gateway().register_model(
                model_id=req.model_id,
                name=req.name,
                version=req.version,
                architecture=req.architecture,
                checkpoint_path=req.checkpoint_path,
                provenance=req.provenance,
                config=req.config,
                actor=req.actor,
            )
            return rec.to_dict()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @router.post("/models/{model_id}/evaluate")
    def evaluate_model(model_id: str, policy_id: Optional[str] = None):
        try:
            return get_gateway().evaluate_policy(model_id, policy_id=policy_id).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


    @router.post("/models/{model_id}/passport/issue")
    def issue_passport(model_id: str, actor: str = "api_security_officer", policy_id: Optional[str] = None):
        try:
            return get_gateway().issue_passport(model_id, policy_id=policy_id, actor=actor).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PassportLifecycleError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc


    @router.get("/passports/{passport_id}/verify")
    def verify_passport(passport_id: str):
        valid, reason, passport = get_gateway().verify_passport(passport_id)
        return {
            "valid": valid,
            "reason": reason,
            "passport": passport.to_dict() if passport else None,
        }


    @router.post("/passports/{passport_id}/revoke")
    def revoke_passport(passport_id: str, req: RevokeRequest):
        try:
            return get_gateway().revoke_passport(passport_id, reason=req.reason, actor=req.actor).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @router.post("/models/{model_id}/quarantine")
    def quarantine_model(model_id: str, req: QuarantineRequest):
        try:
            return get_gateway().quarantine_model(model_id, reason=req.reason, actor=req.actor).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


    @router.post("/models/{model_id}/review")
    def review_model(model_id: str, req: ReviewRequest):
        try:
            model, evaluation, passport = get_gateway().review_and_reverify_model(
                model_id,
                reviewer=req.reviewer,
                review_notes=req.review_notes,
                issue_new_passport=req.issue_new_passport,
            )
            return {
                "model": model.to_dict(),
                "evaluation": evaluation.to_dict(),
                "passport": passport.to_dict() if passport else None,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PassportLifecycleError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @router.post("/authorize")
    def authorize_inference(req: AuthorizeRequest):
        decision = get_gateway().authorize_inference(
            model_id=req.model_id,
            checkpoint_path=req.checkpoint_path,
            operation=req.operation,
            actor=req.actor,
        )
        if not decision.allowed:
            raise HTTPException(status_code=403, detail=decision.to_dict())
        return decision.to_dict()


    @router.get("/context/{model_id}")
    def get_integration_context(model_id: str):
        """Structured integration contract for downstream Blue Team modules."""
        return get_gateway().get_admission_context(model_id)


    @router.get("/events")
    def list_events(model_id: Optional[str] = None, limit: int = 100):
        return [e.to_dict() for e in get_gateway().store.list_events(model_id=model_id, limit=limit)]
