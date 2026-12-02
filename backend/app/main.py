from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.gateway import router as blue_team_gateway_router

app = FastAPI(
    title="ModelShield API",
    description="Security, Guardrails, and Monitoring for AI/ML Inference Pipelines",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if blue_team_gateway_router is not None:
    app.include_router(blue_team_gateway_router)


@app.get("/")
def read_root():
    return {
        "service": "ModelShield API",
        "status": "healthy",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}
