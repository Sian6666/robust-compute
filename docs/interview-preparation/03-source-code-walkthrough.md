# 3. Source Code Walkthrough

## Begin at the user interface

- `app.py` registers Streamlit navigation. Chat and Settings are the primary entries; project/research links are de-emphasized inside a collapsed section.
- `app_pages/chat.py` reads persisted conversations, starts a conversation, renders messages, checks adapter status, accepts a prompt only when `available` and `automatic` are supported, and shows the response and execution metadata.
- `app_pages/settings.py` configures the inference service URL. The credential is sourced from the environment, not displayed as a plain settings value.
- `app_pages/research.py` lists actual recorded runs and exposes project tools; it does not implement a dataset experiment runner.

## Follow the application service

Open `robustcompute/application/service.py` and trace `execute_prompt`:

1. Validate a non-empty prompt and a maximum length of 20,000 characters.
2. Resolve the configured adapter and check status/capabilities.
3. Reject unavailable inference (503) and unsupported mode (422).
4. Call the adapter and validate the result shape (`response` must be a string; `metrics` must be a mapping).
5. Persist failure or completion and return the recorded result. Remote execution errors map to gateway/timeout errors (502/504).

This service owns application-level validation and persistence. It does not contain router feature engineering or select a research action.

## Inspect integration modules

### `inference.py`

Contains the inference adapter contract, URL validation, remote HTTP implementation, status caching, environment/configuration resolution, and forwarding to the service endpoints. The expected remote API is `GET /api/system/status` and `POST /api/inference/run`. A URL alone does not create that service.

### `providers.py`

Contains a provider protocol and an OpenAI-compatible HTTP completion adapter using Python's standard-library URL tools. It can report models/capabilities and completion usage/elapsed information. This is not universal provider support and is not currently the research router's model call.

### `database.py`

Creates/uses local SQLite tables for experiments, conversations, messages, and settings; includes indexes and transaction/connection management. Local persistence is not multi-user tenancy.

### `api.py`

FastAPI routes translate requests into application operations. Request-ID middleware supports correlation. There is no auth middleware in this implementation.

## Research package map

| Path | What to say |
|---|---|
| `core/task.py` | `Task` stores ID, dataset name, question, ground truth, and metadata. |
| `core/context.py` | `InferenceContext` passes the BASE result and optional budget to actions. |
| `core/result.py` | `ActionResult` carries answer/quality, tokens, latency, CUDA/runtime and GPU telemetry, cost, metadata. |
| `models/llm.py` | `LocalLLM` loads a Hugging Face tokenizer/model when constructed; it supports prompt generation, timing and optional token uncertainty metrics. |
| `models/inference_state.py` | Holds tokenized prefix and KV cache data for reusable prefill paths. |
| `state/state_builder.py` | Combines normalized sentence embedding and structured pre-decision features; avoids ground-truth and counterfactual escalation outcomes. |
| `actions/base_inference.py` | GSM8K BASE prompt, short output cap, GSM8K scoring. |
| `actions/stop.py` | Preserves base answer/quality and sets additional action resource usage to zero. |
| `actions/reason.py` | Longer math reasoning generation and GSM8K score. |
| `actions/hotpot_base.py`, `hotpot_reason.py` | Closed-book HotpotQA answer and reasoning variants. |
| `actions/retrieve.py` | Retrieves top passages from supplied HotpotQA context, adds them to prompt, scores answer. |
| `retrieval/dense_retriever.py` | SentenceTransformer embeddings and FAISS inner-product search over provided context paragraphs. |
| `evaluation/` | Dataset-specific answer normalization and scoring, plus split/routing evaluation utilities. |
| `routing/router.py`, `baselines.py` | Empty placeholders at audited repository head; do not describe an implemented online router here. |

## Research scripts and artifacts

`scripts/train_gsm8k_router_demo.py` trains a Ridge model for reason-gain prediction, uses train/validation/test splits, applies a threshold/cost proxy, then records held-out decisions. `scripts/train_hotpot_router.py` models REASON and RETRIEVE gain for HotpotQA and evaluates several cost weights on a validation split. `scripts/train_unified_router.py` adds task classification across GSM8K/HotpotQA and action gain models, with explicit unsupported-action masking. Each is an offline experiment over recorded results, not the app's live inference call path.

`data/traces/` stores collected traces/checkpoints; `data/states/` stores cached states; `results/router/` stores trained joblib models, decision tables, and configs. Some artifacts are large/generated; they are research provenance, not required runtime app dependencies.

## Windows entry points

`run_dashboard.ps1` starts Streamlit with the project Python environment. `run_api.ps1` launches Uvicorn bound to `127.0.0.1`, appropriate for local development. `requirements-app.txt` installs the UI/API dependencies. The top-level `requirements.txt` is research-focused and `requirements-test.txt` layers test requirements over app requirements.

## Code-reading order

1. `app.py` and `chat.py`
2. `application/service.py`
3. `application/inference.py` and `database.py`
4. `application/api.py` and `providers.py`
5. `core/`, then `actions/`
6. `state/state_builder.py`, model and retrieval modules
7. one training script and its input/output files
8. replay page and tests
