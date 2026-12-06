import pytest
from fastapi import HTTPException
from starlette.requests import Request
from robustcompute.application import database
from robustcompute.application import inference
from robustcompute.application.api import (InferenceEndpoint, InferenceRequest, health,
    inference_settings, run_inference, system_status, update_inference_settings)
from robustcompute.application.providers import OpenAICompatibleProvider
from robustcompute.application.service import UnsupportedMode, execute_prompt

@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "experiments.sqlite3"

def test_experiment_round_trip_filter_and_summary(db_path):
    row=database.create_experiment({"experiment_id":"e-1","request_id":"r-1","status":"completed",
        "prompt":"hello","routing_strategy":"adaptive","selected_action":"REASON",
        "metrics":{"latency_ms":125.0,"input_tokens":8,"output_tokens":3}},db_path)
    assert row["experiment_id"]=="e-1"
    assert row["metrics"]["latency_ms"]==125.0
    assert database.get_experiment("e-1",db_path)["response"] is None
    assert len(database.list_experiments(search="hello",path=db_path))==1
    summary=database.analytics_summary(db_path)
    assert summary["total_experiments"]==1
    assert summary["averages"]["latency_ms"]==125.0
    assert summary["action_distribution"]=={"REASON":1}

def test_missing_metrics_remain_missing(db_path):
    database.create_experiment({"experiment_id":"e-2","status":"unavailable"},db_path)
    summary=database.analytics_summary(db_path)
    assert summary["averages"]["latency_ms"] is None
    assert summary["completed_experiments"]==0

def test_conversation_and_messages_persist(db_path):
    conversation_id=database.create_conversation("Question thread",db_path)
    database.add_message(conversation_id,"user","What is adaptive routing?",path=db_path)
    database.add_message(conversation_id,"assistant","A research method.",
        execution={"route":"STOP"},path=db_path)
    messages=database.list_messages(conversation_id,path=db_path)
    assert [m["role"] for m in messages]==["user","assistant"]
    assert messages[1]["execution"]["route"]=="STOP"

def test_adapter_is_lazy_and_registerable(monkeypatch):
    monkeypatch.delenv("ROBUSTCOMPUTE_ADAPTER",raising=False)
    inference.register_adapter(None)
    assert inference.get_adapter() is None
    class FakeAdapter:
        def status(self): return {"available":True,"supported_modes":["baseline","adaptive"]}
    fake=FakeAdapter(); inference.register_adapter(fake)
    assert inference.get_adapter() is fake
    assert inference.adapter_status()=={"available":True,"supported_modes":["baseline","adaptive"]}
    inference.register_adapter(None)

def _request(request_id="test-request"):
    request=Request({"type":"http","method":"POST","path":"/api/inference/run","headers":[]})
    request.state.request_id=request_id
    return request

def test_unavailable_inference_is_recorded_not_simulated(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"api.sqlite3"))
    inference.register_adapter(None)
    with pytest.raises(HTTPException) as error:
        run_inference(InferenceRequest(prompt="new prompt",mode="adaptive"),_request())
    assert error.value.status_code==503
    rows=database.list_experiments()
    assert len(rows)==1 and rows[0]["status"]=="unavailable"
    assert rows[0]["response"] is None

def test_api_health_status_and_endpoint_settings(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"routes.sqlite3"))
    monkeypatch.delenv("ROBUSTCOMPUTE_REMOTE_INFERENCE_URL",raising=False)
    monkeypatch.delenv("ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN",raising=False)
    inference.register_adapter(None)
    assert health()=={"status":"ok","database":"connected"}
    assert system_status()["inference"]["available"] is False
    assert inference_settings()["source"]=="not configured"
    saved=update_inference_settings(InferenceEndpoint(endpoint="https://service.example/v1"))
    assert saved["endpoint"]=="https://service.example/v1"
    assert saved["credentials_required_in_environment"] is False

def test_configured_adapter_result_is_persisted(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"api.sqlite3"))
    class Adapter:
        def run(self,*,prompt,mode,request_id):
            return {"response":"real adapter output","model_name":"fixture-model","selected_action":"REASON","metrics":{"latency_ms":12.5}}
        def status(self): return {"available":True,"supported_modes":["baseline","adaptive"]}
    inference.register_adapter(Adapter())
    result=run_inference(InferenceRequest(prompt="new prompt",mode="adaptive"),_request("request-2"))
    assert result["status"]=="completed"
    assert result["response"]=="real adapter output"
    row=database.get_experiment(result["experiment_id"])
    assert row["request_id"]=="request-2"
    assert row["metrics"]["latency_ms"]==12.5
    inference.register_adapter(None)

def test_adapter_timeout_is_reported_and_recorded(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"api.sqlite3"))
    class TimedOutAdapter:
        def run(self,**_kwargs): raise TimeoutError("deadline exceeded")
        def status(self): return {"available":True,"supported_modes":["automatic","baseline","adaptive"]}
    inference.register_adapter(TimedOutAdapter())
    with pytest.raises(HTTPException) as error:
        run_inference(InferenceRequest(prompt="prompt"),_request("timeout-request"))
    assert error.value.status_code==504
    assert database.list_experiments()[0]["status"]=="failed"
    inference.register_adapter(None)

def test_remote_adapter_uses_configured_http_contract(monkeypatch):
    seen=[]
    class Response:
        def __init__(self,body): self.body=body
        def __enter__(self): return self
        def __exit__(self,*_args): return False
        def read(self): return self.body
    def fake_urlopen(request,timeout):
        seen.append((request,timeout))
        if request.full_url.endswith("/api/system/status"):
            return Response(b'{"inference":{"available":true,"supported_modes":["baseline"]}}')
        return Response(b'{"status":"completed","response":"remote result","selected_action":"STOP","metrics":{"latency_ms":4.0}}')
    monkeypatch.setattr(inference,"urlopen",fake_urlopen)
    remote=inference.RemoteHTTPAdapter("https://inference.example/","token",timeout_seconds=20)
    assert remote.status()["supported_modes"]==["baseline"]
    result=remote.run(prompt="hello",mode="baseline",request_id="r-1")
    assert result["response"]=="remote result"
    assert seen[0][1]==5
    assert seen[1][0].get_header("Authorization")=="Bearer token"
    assert seen[1][0].get_header("X-request-id")=="r-1"

def test_openai_compatible_provider_normalizes_response_without_leaking_key(monkeypatch):
    seen=[]
    class Response:
        def __init__(self,body): self.body=body
        def __enter__(self): return self
        def __exit__(self,*_args): return False
        def read(self): return self.body
    def fake_urlopen(request,timeout):
        seen.append(request)
        if request.full_url.endswith("/models"):
            return Response(b'{"data":[{"id":"model-a"}]}')
        return Response(b'{"model":"model-a","choices":[{"message":{"content":"Answer"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}')
    monkeypatch.setattr("robustcompute.application.providers.urlopen",fake_urlopen)
    provider=OpenAICompatibleProvider("https://provider.example/v1","model-a","secret-token")
    status=provider.status()
    result=provider.complete([{"role":"user","content":"hello"}],max_tokens=40)
    assert status["available"] and status["models"]==["model-a"]
    assert result.response=="Answer" and result.usage["total_tokens"]==5
    assert seen[1].get_header("Authorization")=="Bearer secret-token"
    assert "secret-token" not in repr(status) and "secret-token" not in repr(result)

def test_provider_rejects_credentials_in_endpoint_url():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("https://user:secret@provider.example/v1","model-a")

def test_product_request_requires_real_automatic_route(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"api.sqlite3"))
    class BaselineOnly:
        def status(self): return {"available":True,"supported_modes":["baseline"]}
        def run(self,**_kwargs): raise AssertionError("must not bypass routing")
    inference.register_adapter(BaselineOnly())
    with pytest.raises(UnsupportedMode):
        execute_prompt("question","automatic","request-auto")
    inference.register_adapter(None)

def test_automatic_route_uses_adapter_result_and_persists_provenance(monkeypatch,tmp_path):
    monkeypatch.setenv("ROBUSTCOMPUTE_DB",str(tmp_path/"automatic.sqlite3"))
    class AutomaticAdapter:
        def status(self):
            return {"available":True,"supported_modes":["automatic"],"provider":"provider-a"}
        def run(self,**_kwargs):
            return {"response":"real routed answer","provider":"provider-a","model":"model-a",
                    "route":"REASON","metrics":{"latency_ms":8.2},
                    "metric_provenance":{"latency_ms":"measured"}}
    inference.register_adapter(AutomaticAdapter())
    try:
        result=execute_prompt("question","automatic","request-auto-success")
        assert result["response"]=="real routed answer"
        assert result["execution"]["metric_provenance"]=={"latency_ms":"measured"}
        row=database.get_experiment(result["experiment_id"])
        assert row["status"]=="completed" and row["selected_action"]=="REASON"
    finally:
        inference.register_adapter(None)

def test_empty_prompts_are_rejected_before_inference():
    with pytest.raises(ValueError,match="empty"):
        execute_prompt("  ","automatic","empty-request")
