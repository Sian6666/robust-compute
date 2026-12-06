"""Optional HTTP API; no model imports occur until a configured adapter is called."""
import csv
import io
import logging
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Any, Literal
from robustcompute.application import database
from robustcompute.application.inference import adapter_status, display_service_endpoint, validate_service_endpoint
from robustcompute.application.service import InferenceExecutionError, InferenceUnavailable, UnsupportedMode, execute_prompt

logging.basicConfig(level=logging.INFO)
logger=logging.getLogger("robustcompute.api")

@asynccontextmanager
async def lifespan(_app):
    database.initialize()
    yield

app=FastAPI(title="RobustCompute API",version="0.2.0",lifespan=lifespan)

class InferenceRequest(BaseModel):
    prompt: str=Field(min_length=1,max_length=20000)
    mode: Literal["automatic","baseline","adaptive"]="automatic"
    metadata: dict=Field(default_factory=dict)

class ExperimentCreate(BaseModel):
    experiment_id: str=Field(min_length=1,max_length=128)
    status: Literal["completed","failed","unavailable","running"]
    request_id: str|None=None
    created_at: str|None=None
    prompt: str|None=None
    dataset_id: str|None=None
    model_name: str|None=None
    routing_strategy: str|None=None
    selected_action: str|None=None
    response: str|None=None
    metrics: dict[str,Any]=Field(default_factory=dict)
    metadata: dict[str,Any]=Field(default_factory=dict)
    error: str|None=None

class InferenceEndpoint(BaseModel):
    endpoint: str|None=None

@app.middleware("http")
async def request_id_middleware(request:Request,call_next):
    request.state.request_id=request.headers.get("X-Request-ID") or str(uuid.uuid4())
    response=await call_next(request); response.headers["X-Request-ID"]=request.state.request_id; return response

@app.get("/health")
def health():
    try: database.initialize(); db="connected"
    except Exception as exc: db=f"error: {exc}"
    return {"status":"ok" if db=="connected" else "degraded","database":db}

@app.get("/api/system/status")
def system_status():
    import platform
    from pathlib import Path
    return {"application_version":"0.2.0","python":platform.python_version(),"platform":platform.platform(),
      "database":str(database.database_path()),"inference":adapter_status(),
      "datasets":[p.name for p in Path("data/traces").glob("*.csv")],
      "router_artifacts":[p.name for p in Path("results/router").glob("*.joblib")]}

@app.post("/api/inference/run")
def run_inference(payload:InferenceRequest,request:Request):
    request_id=request.state.request_id
    try:
        result=execute_prompt(payload.prompt,payload.mode,request_id,payload.metadata)
        return {**result,"model_name":result["execution"].get("model"),
                "provider":result["execution"].get("provider"),"route":result["execution"].get("route"),
                "explanation":result["execution"].get("explanation"),"metrics":result["execution"].get("metrics",{}),
                "metric_provenance":result["execution"].get("metric_provenance",{})}
    except Exception as exc:
        if isinstance(exc,(InferenceUnavailable,UnsupportedMode,InferenceExecutionError,ValueError)):
            raise HTTPException(exc.status_code if hasattr(exc,"status_code") else 422,
                                detail={"request_id":request_id,"error":str(exc)}) from exc
        logger.exception("Request failed request_id=%s",request_id)
        raise HTTPException(500,detail={"request_id":request_id,"error":"Request failed"}) from exc

@app.get("/api/settings/inference")
def inference_settings():
    endpoint=database.get_app_setting("inference_service_endpoint")
    environment_endpoint=__import__("os").environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_URL")
    return {"endpoint":display_service_endpoint(environment_endpoint or endpoint),
            "source":"environment" if environment_endpoint else ("local settings" if endpoint else "not configured"),
            "credentials_required_in_environment":bool(__import__("os").environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN"))}

@app.put("/api/settings/inference")
def update_inference_settings(payload:InferenceEndpoint):
    import os
    if os.environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_URL"):
        raise HTTPException(409,detail="Endpoint is managed by ROBUSTCOMPUTE_REMOTE_INFERENCE_URL")
    try: endpoint=validate_service_endpoint(payload.endpoint) if payload.endpoint else None
    except ValueError as exc: raise HTTPException(422,detail=str(exc)) from exc
    database.set_app_setting("inference_service_endpoint",endpoint)
    return inference_settings()

@app.get("/api/experiments")
def experiments(limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0),search:str|None=None,status:str|None=None):
    return {"items":database.list_experiments(limit,offset,search,status),"limit":limit,"offset":offset}

@app.get("/api/experiments/{experiment_id}")
def experiment(experiment_id:str):
    item=database.get_experiment(experiment_id)
    if item is None: raise HTTPException(404,detail="Experiment not found")
    return item

@app.post("/api/experiments",status_code=201)
def create_experiment(payload:ExperimentCreate):
    try: return database.create_experiment(payload.model_dump() if hasattr(payload,"model_dump") else payload.dict())
    except Exception as exc: raise HTTPException(422,detail=str(exc)) from exc

@app.get("/api/analytics/summary")
def analytics(): return database.analytics_summary()

@app.get("/api/exports/experiments")
def export_experiments():
    rows=database.list_experiments(limit=500); output=io.StringIO()
    fields=["experiment_id","created_at","status","model_name","routing_strategy","selected_action","dataset_id","prompt","response","metrics","metadata","error"]
    writer=csv.DictWriter(output,fieldnames=fields); writer.writeheader()
    for row in rows: writer.writerow({**row,"metrics":str(row.get("metrics",{})),"metadata":str(row.get("metadata",{}))})
    return StreamingResponse(iter([output.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=robustcompute-experiments.csv"})
