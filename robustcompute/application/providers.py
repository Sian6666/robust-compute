"""Provider adapters for orchestration services; they do not select research routes."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass
class ProviderResult:
    response: str
    provider: str
    model: str
    latency_ms: float
    usage: dict[str, int | None]


class ProviderAdapter(Protocol):
    """Low-level model provider contract for a routing/orchestration service."""
    def status(self) -> dict[str, Any]: ...
    def list_models(self) -> list[str]: ...
    def complete(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> ProviderResult: ...


class OpenAICompatibleProvider:
    """Minimal chat-completions client using only the Python standard library."""
    name="openai-compatible"

    def __init__(self,base_url: str,model: str,api_key: str | None=None,timeout_seconds: float=60):
        parsed=urlsplit(base_url.strip())
        if parsed.scheme not in {"http","https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Provider URL must be http(s) and cannot contain credentials or query parameters")
        if not model.strip(): raise ValueError("A provider model name is required")
        self.base_url=base_url.rstrip("/")
        self.model=model.strip()
        self._api_key=api_key
        self.timeout_seconds=timeout_seconds

    @classmethod
    def from_environment(cls):
        base=os.environ.get("ROBUSTCOMPUTE_PROVIDER_BASE_URL","")
        model=os.environ.get("ROBUSTCOMPUTE_PROVIDER_MODEL","")
        if not base or not model: return None
        return cls(base,model,os.environ.get("ROBUSTCOMPUTE_PROVIDER_API_KEY"))

    def _request(self,path,method="GET",payload=None):
        headers={"Accept":"application/json"}; body=None
        if payload is not None:
            headers["Content-Type"]="application/json"
            body=json.dumps(payload,allow_nan=False).encode("utf-8")
        if self._api_key: headers["Authorization"]=f"Bearer {self._api_key}"
        request=Request(self.base_url+path,data=body,headers=headers,method=method)
        try:
            with urlopen(request,timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"Provider returned HTTP {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError("Could not reach configured provider") from exc

    def list_models(self) -> list[str]:
        payload=self._request("/models")
        return [str(item["id"]) for item in payload.get("data",[]) if isinstance(item,dict) and item.get("id")]

    def status(self) -> dict[str,Any]:
        try:
            models=self.list_models()
            return {"available":self.model in models,"provider":self.name,"model":self.model,
                    "models":models,"capabilities":{"chat_completions":True,"streaming":False},
                    "reason":None if self.model in models else "Configured model was not listed by the provider"}
        except Exception as exc:
            return {"available":False,"provider":self.name,"model":self.model,"models":[],
                    "capabilities":{"chat_completions":True,"streaming":False},"reason":str(exc)}

    def complete(self,messages: list[dict[str,str]],*,max_tokens: int | None=None) -> ProviderResult:
        payload={"model":self.model,"messages":messages,"stream":False}
        if max_tokens is not None: payload["max_tokens"]=max_tokens
        start=time.perf_counter()
        response=self._request("/chat/completions","POST",payload)
        elapsed=(time.perf_counter()-start)*1000.0
        choices=response.get("choices") or []
        if not choices or not isinstance(choices[0].get("message"),dict):
            raise RuntimeError("Provider response did not include a chat message")
        content=choices[0]["message"].get("content")
        if isinstance(content,list): content="".join(part.get("text","") for part in content if isinstance(part,dict))
        if not isinstance(content,str): raise RuntimeError("Provider response content must be text")
        usage=response.get("usage") or {}
        return ProviderResult(response=content,provider=self.name,
            model=str(response.get("model") or self.model),latency_ms=elapsed,
            usage={"input_tokens":usage.get("prompt_tokens"),
                   "output_tokens":usage.get("completion_tokens"),
                   "total_tokens":usage.get("total_tokens")})
