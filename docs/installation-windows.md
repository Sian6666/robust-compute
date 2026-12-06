# Windows installation

## Lightweight setup

Use Python 3.10 or newer in PowerShell from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
.\run_dashboard.ps1
```

The dashboard does not download Qwen weights, train models, or require CUDA. It stores conversations and application runs in `data/application/experiments.sqlite3`. To change that path, set `$env:ROBUSTCOMPUTE_DB` before launch. The optional FastAPI server is separate: `.\run_api.ps1`.

## Connect a routing service

In Settings, enter a base URL for the teammate-owned RobustCompute orchestration service. Or configure it in the process environment before launch:

```powershell
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_URL = 'https://inference-host.example'
$env:ROBUSTCOMPUTE_REMOTE_TIMEOUT_SECONDS = '120'
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN = 'set-only-if-required'
```

The service must implement `GET /api/system/status` and `POST /api/inference/run`. Status must report availability and supported modes; chat requires `automatic`. Inference must return a real response and may include provider, model, route, explanation, and measurements. Details are in [inference-adapter.md](inference-adapter.md).

The URL setting does not create this service or connect the missing research orchestration automatically. Without that integration, the workspace opens normally, shows disconnected status, and does not send prompts or invent answers. The current OpenAI-compatible provider class is not wired into the research router.

## Credentials and security

Never include credentials in a URL or commit them. The remote client reads its token from `ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN`; Settings does not display or save it. The application has no authentication, and Research navigation is not an access-control boundary. Keep this version on a trusted local machine/network.

## Tests

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q tests/test_application.py
python -m pytest -q tests
```

Application tests use temporary SQLite and fake adapters without loading a model. The original GSM8K suite requires `datasets` and may require cached data or network access. Keep test outcomes separate from model evaluation.
