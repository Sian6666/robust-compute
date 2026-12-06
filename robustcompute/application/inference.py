"""Provider-neutral contract for the RobustCompute orchestration service."""
from __future__ import annotations

import importlib
import json
import os
import time
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class InferenceAdapter(Protocol):
    """Connects this app to an orchestration service, independent of model vendor."""
    def run(self, *, prompt: str, mode: str, request_id: str) -> dict[str, Any]: ...
    def status(self) -> dict[str, Any]: ...


def validate_service_endpoint(value: str) -> str:
    value=value.strip()
    parsed=urlsplit(value)
    if parsed.scheme not in {"http","https"} or not parsed.hostname:
        raise ValueError("Use a valid http:// or https:// service URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Do not put credentials, query parameters, or fragments in the service URL")
    return value.rstrip("/")

def display_service_endpoint(value: str | None) -> str:
    if not value: return ""
    try:
        parsed=urlsplit(value)
        if not parsed.scheme or not parsed.hostname: return "Configured endpoint (hidden)"
        host=parsed.hostname
        if parsed.port: host=f"{host}:{parsed.port}"
        return f"{parsed.scheme}://{host}{parsed.path.rstrip('/')}"
    except ValueError:
        return "Configured endpoint (hidden)"


class RemoteHTTPAdapter:
    """HTTP client for a RobustCompute inference/orchestration service."""
    def __init__(self,base_url,token=None,timeout_seconds=120):
        self.base_url=validate_service_endpoint(base_url)
        self.token=token
        self.timeout_seconds=timeout_seconds

    def _request(self,path,method="GET",payload=None,request_id=None,timeout=None):
        headers={"Accept":"application/json"}; body=None
        if payload is not None:
            headers["Content-Type"]="application/json"
            body=json.dumps(payload,allow_nan=False).encode("utf-8")
        if request_id: headers["X-Request-ID"]=request_id
        if self.token: headers["Authorization"]=f"Bearer {self.token}"
        req=Request(self.base_url+path,data=body,headers=headers,method=method)
        try:
            with urlopen(req,timeout=timeout or self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            message=exc.read().decode("utf-8",errors="replace")
            raise RuntimeError(f"Inference service returned HTTP {exc.code}: {message}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach inference service: {exc.reason}") from exc

    def status(self):
        response=self._request("/api/system/status",timeout=min(self.timeout_seconds,5))
        state=response.get("inference",{})
        return {"available":bool(state.get("available")),
                "supported_modes":state.get("supported_modes",[]),
                "provider":state.get("provider"),
                "models":state.get("models",[]),
                "model_name":state.get("model_name"),
                "reason":state.get("reason")}

    def run(self,*,prompt,mode,request_id):
        result=self._request("/api/inference/run","POST",{"prompt":prompt,"mode":mode},request_id)
        if result.get("status")!="completed":
            raise RuntimeError(result.get("error","Inference service did not complete the request"))
        return {"response":result.get("response"),"provider":result.get("provider"),
                "model":result.get("model") or result.get("model_name"),
                "route":result.get("route") or result.get("selected_action"),
                "explanation":result.get("explanation"),"decision":result.get("decision",{}),
                "metrics":result.get("metrics",{}),"metric_provenance":result.get("metric_provenance",{}),
                "metadata":result.get("metadata",{})}


_adapter=None
_adapter_config=None
_manual_override=False
_status_cache=None
_status_cache_key=None
_status_cache_until=0.0


def register_adapter(adapter):
    """Install an adapter explicitly (used by embedding applications and tests)."""
    global _adapter,_adapter_config,_manual_override,_status_cache,_status_cache_key,_status_cache_until
    _adapter=adapter; _adapter_config=("manual",id(adapter)); _manual_override=True
    _status_cache=None; _status_cache_key=None; _status_cache_until=0.0


def reset_adapter():
    global _adapter,_adapter_config,_manual_override,_status_cache,_status_cache_key,_status_cache_until
    _adapter=None; _adapter_config=None; _manual_override=False
    _status_cache=None; _status_cache_key=None; _status_cache_until=0.0


def get_adapter():
    global _adapter,_adapter_config,_manual_override
    if _manual_override: return _adapter
    target=os.environ.get("ROBUSTCOMPUTE_ADAPTER")
    if target:
        config=("factory",target)
        if config!=_adapter_config:
            module,sep,factory=target.partition(":")
            if not sep: raise RuntimeError("ROBUSTCOMPUTE_ADAPTER must be module:factory")
            _adapter=getattr(importlib.import_module(module),factory)()
            _adapter_config=config
        return _adapter
    endpoint=os.environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_URL")
    if not endpoint:
        from robustcompute.application.database import get_app_setting
        endpoint=get_app_setting("inference_service_endpoint")
    if not endpoint:
        _adapter=None; _adapter_config=None
        return None
    timeout=float(os.environ.get("ROBUSTCOMPUTE_REMOTE_TIMEOUT_SECONDS","120"))
    token=os.environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN")
    config=("remote",endpoint,timeout,token)
    if config!=_adapter_config:
        _adapter=RemoteHTTPAdapter(endpoint,token,timeout)
        _adapter_config=config
    return _adapter


def adapter_status(force_refresh=False):
    global _status_cache,_status_cache_key,_status_cache_until
    try:
        adapter=get_adapter()
        key=id(adapter) if adapter else None
        now=time.monotonic()
        if not force_refresh and _status_cache is not None and key==_status_cache_key and now<_status_cache_until:
            return dict(_status_cache)
        result=adapter.status() if adapter else {"available":False,"reason":"No inference service configured"}
    except Exception as exc:
        key=None; result={"available":False,"reason":f"Inference service configuration error: {exc}"}
    _status_cache=dict(result); _status_cache_key=key; _status_cache_until=time.monotonic()+10.0
    return dict(_status_cache)
