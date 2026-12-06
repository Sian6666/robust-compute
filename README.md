# RobustCompute

RobustCompute is a research-backed project exploring how an AI system can choose an inference action under changing task, resource, and risk constraints. The repository combines the original routing research and its datasets/artifacts with a lightweight application and backend integration layer.

> **Current status:** the offline research replay works from stored traces. The chat, API, persistence, and provider boundary are implemented, but a general live prompt-to-router integration is still required from the research team. The application does not fabricate inference results.

## Problem

Many AI applications use one fixed inference path for every request. RobustCompute studies whether selecting among available actions can improve the quality/resource trade-off. The research work evaluates this using task datasets, measured traces, and learned routing components. The application layer is intended to make that work accessible through a small user workspace and a consistent service boundary.

## Architecture

```mermaid
flowchart LR
  User --> UI[Streamlit workspace]
  UI --> Service[Application service]
  Service --> Orchestrator[Configured inference orchestration service]
  Orchestrator --> Router[Research team's routing and action logic]
  Router --> Adapter[Provider adapters]
  Adapter --> Model[Qwen or another explicitly integrated provider]
  Service --> DB[(Local SQLite: chats and runs)]
  ResearchTools --> Replay[Offline trace replay]
  Replay --> Artifacts[Existing traces and results]
```

The orchestration-to-router integration shown above is a documented contract, **not a completed end-to-end connection** in this repository. The provider adapter is a building block; it is not connected to the research router. See [architecture](docs/software-architecture.md) and the [inference adapter contract](docs/inference-adapter.md).

## Implemented features

- **Streamlit workspace:** Chat and Settings in the primary navigation; research tools are tucked into a collapsed section in Settings.
- **Conversation and run persistence:** local SQLite stores chat messages, settings, and actual application run records.
- **FastAPI backend:** health and system status, inference forwarding, settings, experiment records, analytics summary, and CSV export. See the [API reference](docs/api.md).
- **Inference integration boundary:** a vendor-neutral service contract and configurable remote HTTP adapter, with bounded request timeouts.
- **Provider building block:** a standard-library OpenAI-compatible chat-completions adapter that reports models, capabilities, usage, and elapsed time. It does not decide routes.
- **Research replay:** existing offline trace analysis and recorded results are preserved. Replay does not execute new inference.
- **Lightweight local setup:** no local Qwen weights, CUDA, model training, Docker, or database service is required for the application shell.

## Technology

Python 3.10+, Streamlit, FastAPI, SQLite, pandas, NumPy, scikit-learn, joblib, and Python's standard-library HTTP client. The chat application does not instantiate the research model at startup.

## Run on Windows

From PowerShell in the repository directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
.\run_dashboard.ps1
```

The dashboard opens locally (usually `http://localhost:8501`). To start the optional API in a second terminal:

```powershell
.\run_api.ps1
```

The API's interactive documentation is at `http://127.0.0.1:8000/docs`. Application data defaults to `data/application/experiments.sqlite3`; set `ROBUSTCOMPUTE_DB` to use another local path.

### Connect a live inference service

Configure the service base URL in Settings, or before starting the app:

```powershell
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_URL = 'https://your-inference-service.example'
$env:ROBUSTCOMPUTE_REMOTE_TIMEOUT_SECONDS = '120'
$env:ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN = 'set-only-if-required'
```

The service must implement `GET /api/system/status` and `POST /api/inference/run`, and advertise `automatic` before the chat input is enabled. Keep credentials in environment variables. Full details are in [Windows setup](docs/installation-windows.md).

## Tests

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q tests/test_application.py
python -m pytest -q tests
```

Application tests use temporary SQLite and fake adapters; they do not load Qwen. The original GSM8K tests require the Hugging Face `datasets` dependency and may require cached data or network access. A test pass is not a model evaluation result.

## Known limitations

- The research modules do not currently expose a general callable that accepts an arbitrary prompt, prepares router inputs, chooses and executes an action, and returns a normalized response. A teammate-owned orchestration integration is still needed for live automatic routing.
- The OpenAI-compatible provider is not connected to the router. Different model APIs and capabilities require explicit adapters and routing support; universal AI compatibility is not claimed.
- No real inference service is bundled or configured by default. Until one is available, chat stays disabled and no answer is simulated.
- The app has no authentication or user roles. Research links are visually de-emphasized, not access-controlled; keep this version on a trusted local machine/network.
- SQLite is local single-user persistence, not a multi-user production database.
- Metric values and measured/estimated provenance are shown only when returned by the configured service. Missing data is not inferred.

## Contribution and ownership

**Bhuvan Reddy / Sian6666 — application and software engineering:** Streamlit workspace and conversation flow, FastAPI application endpoints, provider/inference integration architecture, remote service configuration, SQLite persistence, experiment handling and exports, application tests, Windows run scripts, UX restructuring, and software/API documentation.

**Research teammate — ML and research implementation:** Qwen model integration and inference internals, adaptive routing algorithms, router training and evaluation, dataset processing, research experiments, trace generation, and research result artifacts.

The application contribution does not claim ownership of or changes to the teammate's routing algorithms, model implementation, datasets, or findings. See [software contribution notes](docs/research-paper-contribution.md) for the boundary and [product audit](docs/product-audit.md) for the implementation status.

## Interview preparation

See the [RobustCompute Interview Preparation guide](docs/interview-preparation/README.md) for a source walkthrough, architecture and research explanations, 100 interview questions, debugging scenarios, learning plans, and the [complete printable PDF](docs/interview-preparation/RobustCompute_Complete_Interview_Mastery.pdf).
