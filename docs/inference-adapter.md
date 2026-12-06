# Inference adapter contract

The adapter isolates the application from model initialization and teammate-owned routing internals. Configure a Python factory with `ROBUSTCOMPUTE_ADAPTER=package.module:create_adapter`. Importing `app.py` or the API does not load Qwen; the factory is imported only on first inference request.

```python
class ResearchAdapter:
    def status(self) -> dict:
        # Return {"available": bool, "supported_modes": ["baseline", "adaptive"],
        #         "model_name": str | None, "reason": str | None}.
        # This check should not download weights or start inference.
        ...

    def run(self, *, prompt: str, mode: str, request_id: str) -> dict:
        # mode is "baseline" or "adaptive".
        return {
            "response": "actual generated response",
            "model_name": "actual model identifier",
            "selected_action": "actual action or None",
            "decision": {"actual exposed decision fields": "..."},
            "metrics": {
                "latency_ms": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "peak_memory_mb": None,
                "avg_gpu_utilization": None,
                "energy_j": None,
            },
            "metadata": {},
        }
```

Metric values above document the names and types only; implementations must return measured values or `None`, never these example values. Required output is a mapping with a `response` key; optional fields are stored only when provided. Metrics must be JSON serializable finite numbers or null.

The current `robustcompute.models.llm.LocalLLM` exposes `generate(prompt, task_id, action, ...) -> ActionResult` and loads its tokenizer/model in its constructor. Do not instantiate it from module import or dashboard startup. The repository has separate actions and routers, but no supported end-to-end prompt orchestration factory. The model team must supply the factory and connect their router/action orchestration; this app does not manufacture that logic.

The adapter must bound execution itself: cap generation length, set a deadline for model/service calls where supported, and set connect/read timeouts in any remote HTTP client. The API cannot safely interrupt a synchronous local model kernel. Adapter failures and `TimeoutError` are recorded as failed requests.

For remote inference, the application includes a standard-library HTTP client for a teammate service implementing `GET /api/system/status` and `POST /api/inference/run`. Configure it in PowerShell before starting Streamlit or FastAPI:

```powershell
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_URL = 'https://inference-host.example'
$env:ROBUSTCOMPUTE_REMOTE_TIMEOUT_SECONDS = '120'
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN = 'set-only-if-required'
```

The status endpoint must include `inference.available` and `inference.supported_modes`; the run endpoint must return the same response schema described above. The token is sent as a Bearer token and is never stored in SQLite. Keep service URLs and credentials out of source control. A Python factory set in `ROBUSTCOMPUTE_ADAPTER` takes precedence over the URL-based adapter.
