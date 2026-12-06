# 10. Quick Reference

## Local commands (PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
.\run_dashboard.ps1
```

Optional API in another terminal: `.
un_api.ps1`; docs at `http://127.0.0.1:8000/docs`.

Tests: `python -m pip install -r requirements-test.txt`; `python -m pytest -q tests/test_application.py`; full `python -m pytest -q tests` may require `datasets`, cached data, and network for original research tests.

## Environment settings

| Variable | Purpose |
|---|---|
| `ROBUSTCOMPUTE_DB` | Local SQLite database path |
| `ROBUSTCOMPUTE_REMOTE_INFERENCE_URL` | Base URL of separately hosted inference service |
| `ROBUSTCOMPUTE_REMOTE_TIMEOUT_SECONDS` | Remote adapter timeout |
| `ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN` | Optional secret sent to remote service; never commit |

## Important endpoints

`GET /health` · `GET /api/system/status` · `POST /api/inference/run` · `GET/PUT /api/settings/inference` · `GET/POST /api/experiments` · `GET /api/experiments/{id}` · `GET /api/analytics/summary` · `GET /api/exports/experiments`.

## Status/error meanings

`available` plus supported `automatic` -> UI can accept input. 503 -> service unavailable. 422 -> bad input or unsupported mode. 502 -> upstream/contract failure. 504 -> timeout. No synthetic answer is returned.

## Files to know

UI: `app.py`, `app_pages/chat.py`, `app_pages/settings.py`

Service/API: `robustcompute/application/service.py`, `inference.py`, `providers.py`, `api.py`, `database.py`

Research: `core/`, `actions/`, `state/state_builder.py`, `models/llm.py`, `retrieval/dense_retriever.py`

Training/replay: `scripts/train_*.py`, `pages/8_Offline Trace Replay.py`

Tests: `tests/test_application.py`, `tests/test_gsm8k.py`

Windows: `run_dashboard.ps1`, `run_api.ps1`.

## Research vocabulary in one line

BASE = initial answer; STOP = retain BASE with zero extra work; REASON = longer generation; RETRIEVE = search supplied HotpotQA context and answer with passages; gain = escalation quality minus BASE quality; router state = available pre-decision features; oracle = retrospective best action using known outcomes.

## Safe project claim

“The application and integration boundary are implemented; offline research artifacts are preserved; live adaptive routing from the chat path is not yet integrated.”
