"""Application orchestration and normalized result handling."""
from __future__ import annotations

from uuid import uuid4

from robustcompute.application import database
from robustcompute.application.inference import get_adapter


class InferenceUnavailable(RuntimeError):
    status_code=503

class UnsupportedMode(RuntimeError):
    status_code=422

class InferenceExecutionError(RuntimeError):
    def __init__(self,message,status_code=502):
        super().__init__(message); self.status_code=status_code


def execute_prompt(prompt: str, mode: str, request_id: str, metadata=None):
    """Execute only through a configured orchestration adapter and persist the actual outcome."""
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError("Prompt cannot be empty")
    if len(prompt)>20000: raise ValueError("Prompt exceeds 20,000 characters")
    experiment_id=str(uuid4()); metadata=metadata or {}
    base={"experiment_id":experiment_id,"request_id":request_id,"prompt":prompt,
          "routing_strategy":mode,"metadata":metadata}
    try:
        adapter=get_adapter()
        if adapter is None:
            database.create_experiment({**base,"status":"unavailable","error":"No inference service configured"})
            raise InferenceUnavailable("No inference service configured")
        status=adapter.status()
        if not status.get("available"):
            message=status.get("reason") or "Inference service is unavailable"
            database.create_experiment({**base,"status":"unavailable","error":message})
            raise InferenceUnavailable(message)
        modes=status.get("supported_modes")
        if not isinstance(modes,list) or mode not in modes:
            raise UnsupportedMode(f"Inference service does not support {mode!r}")
    except (InferenceUnavailable,UnsupportedMode):
        raise
    except Exception as exc:
        database.create_experiment({**base,"status":"unavailable","error":str(exc)})
        raise InferenceUnavailable("Could not initialize the inference service") from exc

    try:
        result=adapter.run(prompt=prompt,mode=mode,request_id=request_id)
        if not isinstance(result,dict) or not isinstance(result.get("response"),str):
            raise ValueError("Inference service must return a string response")
        metrics=result.get("metrics") or {}
        if not isinstance(metrics,dict): raise ValueError("Inference service metrics must be an object")
    except Exception as exc:
        status_code=504 if isinstance(exc,TimeoutError) else 502
        database.create_experiment({**base,"status":"failed","error":str(exc)})
        raise InferenceExecutionError("The inference service could not complete this request",status_code) from exc

    provider=result.get("provider")
    model=result.get("model") or result.get("model_name") or status.get("model_name")
    route=result.get("route") or result.get("selected_action")
    explanation=result.get("explanation")
    if not explanation and isinstance(result.get("decision"),dict):
        explanation=result["decision"].get("explanation")
    execution={"provider":provider,"model":model,"route":route,"explanation":explanation,"metrics":metrics,
               "metric_provenance":result.get("metric_provenance",{})}
    database.create_experiment({**base,"model_name":model,"selected_action":route,"response":result["response"],
        "status":"completed","metrics":metrics,"metadata":{**metadata,"provider":provider,"route":route}})
    return {"request_id":request_id,"experiment_id":experiment_id,"status":"completed",
            "response":result["response"],"execution":execution}
