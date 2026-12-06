# 1. Project Mastery

## Explain it in one breath

RobustCompute is a research project about choosing how much inference work to spend on a task. Its repository preserves experiments on actions such as stopping after a short answer, asking for more reasoning, or retrieving evidence. A lightweight Streamlit and FastAPI application provides chat, settings, persistence, and a remote-inference contract. The current app does not connect chat prompts to the research router, so live adaptive routing must not be claimed.

## The problem

A fixed inference path treats every request alike. Some prompts may be answered adequately with a short pass; some may benefit from additional generation; factual questions may need relevant context. Extra work can improve an answer, but consumes latency, tokens, memory, energy, or money. The research asks whether the expected gain from an action justifies its incremental cost.

The application addresses a different, practical problem: research code is difficult for a user to interact with. It adds a small workspace around a service boundary, local conversation persistence, configuration, and recorded-run visibility. It is a product shell and integration layer, not a finished multi-provider routing product.

## Who sees what

The primary Streamlit navigation exposes **Chat** and **Settings**. Research tools and Offline Trace Replay are tucked into a collapsed project-tools section. This reduces clutter but is not access control. The application has no login, permissions, or multi-tenant isolation. Run only in a trusted local environment unless authentication and deployment security are added.

## Feature status

| Capability | Status in this source tree |
|---|---|
| Chat page and conversation history | Implemented; messages and runs persist locally |
| Settings page | Implemented; service URL can be saved; token is read from an environment variable |
| FastAPI health/status/settings/experiment/export endpoints | Implemented |
| Remote inference adapter | Implemented as a contract and HTTP client |
| OpenAI-compatible provider building block | Implemented, but separate from the research router |
| Qwen/model research code | Present in research modules; loads local Hugging Face model when instantiated |
| Offline trace replay | Implemented over existing recorded traces/results |
| Automatic live adaptive routing from Chat | Not connected |
| Universal support for every AI provider | Not implemented; providers need explicit adapters and capability handling |
| Authentication / production multi-user support | Not implemented |

## Architecture in plain language

The user enters a prompt in Streamlit. The app service validates it, selects an inference adapter, checks that the remote service is available and supports the requested mode, forwards the request, validates the returned structure, then stores the actual result or failure in SQLite. FastAPI exposes the same kinds of service operations over HTTP. Research replay is a separate path that analyzes stored rows. The research package contains local model, action, telemetry, retrieval, scoring, and experiment code, but there is no general bridge that takes an arbitrary chat prompt into that action pipeline.

## A sample request

1. The user types in Chat. The UI checks the adapter status and only enables input when status is available and `automatic` is advertised.
2. The UI generates a request ID and calls `execute_prompt`.
3. The service rejects empty or over-20,000-character prompts; it persists the user message and then forwards to the configured adapter.
4. The adapter uses `GET /api/system/status` for readiness and `POST /api/inference/run` for execution. The remote service contract must be provided separately.
5. The response must be an object with a string response and a metrics object. The app persists the response and execution details.
6. Connection, timeout, unavailable, unsupported-mode, and malformed-result errors are recorded and surfaced; the app does not invent a model answer.

## How to discuss ownership

My contribution is the application and software-engineering layer: Streamlit user flows, FastAPI API, provider/inference boundaries, remote configuration, SQLite persistence, experiment views/exports, application tests, Windows launch scripts, and product documentation. My teammate's contribution is the original research and ML work: datasets and traces, model/action experiments, telemetry, routing training/evaluation, and result artifacts. The contribution note and Git history are the sources of record. Do not claim authorship of teammate research.

## Five-minute project walkthrough

1. State the problem and the quality-versus-resource trade-off.
2. State the user's application flow and what is stored.
3. Draw the boundary between `application/service.py`, `application/inference.py`, the external service, and the research package.
4. Explain one research example: a base answer, then choose STOP or an escalation based on predicted gain minus cost.
5. Be candid: offline research artifacts exist, but live Chat-to-router integration, auth, and production multi-user deployment remain work.

## Claims to avoid

- “Chat currently uses Qwen” or “the app routes every prompt adaptively.”
- “It supports every AI.” An OpenAI-compatible adapter is a starting point, not universal compatibility.
- “Trace replay is live inference.” It uses stored traces and outcomes.
- “Research results prove production savings.” They depend on data, split, model, metrics, and cost assumptions.
- “Collapsed research links are private.” They are UI organization only.

## Evidence to open during an interview

`app.py`, `app_pages/chat.py`, `app_pages/settings.py`, `robustcompute/application/service.py`, `robustcompute/application/inference.py`, `robustcompute/application/providers.py`, `robustcompute/application/database.py`, `robustcompute/application/api.py`, `robustcompute/actions/`, `robustcompute/state/state_builder.py`, `scripts/train_unified_router.py`, `pages/8_Offline Trace Replay.py`, and `docs/research-paper-contribution.md`.
