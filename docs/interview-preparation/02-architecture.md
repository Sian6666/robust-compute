# 2. Architecture

## System map

```mermaid
flowchart LR
  User --> UI[Streamlit app]
  UI --> S[Application service]
  S --> A[InferenceAdapter protocol]
  A --> HTTP[Remote HTTP inference service]
  HTTP -. separate integration still needed .-> R[Research actions and router]
  R --> M[Local research model / provider]
  S --> DB[(SQLite conversations, settings, runs)]
  API[FastAPI] --> S
  Replay[Offline trace replay] --> CSV[Recorded traces and outcomes]
```

The dotted connection is a desired integration boundary, not an implemented call. This distinction is the most important architecture fact to keep straight.

## Layers

| Layer | Main files | Responsibility |
|---|---|---|
| Navigation/UI | `app.py`, `app_pages/chat.py`, `settings.py`, `research.py` | Select pages, collect input, show history/status/results |
| Application use case | `robustcompute/application/service.py` | Validate prompt, enforce mode/readiness, invoke adapter, persist outcome |
| Integration contracts | `application/inference.py`, `application/providers.py` | Define app-facing remote inference and OpenAI-compatible provider boundary |
| HTTP API | `application/api.py` | Map HTTP requests and responses to application operations |
| Persistence | `application/database.py` | SQLite tables for experiments, conversations, messages, settings |
| Research core | `core/`, `actions/`, `models/`, `state/`, `routing/` | Task and result models, action execution, state and model code |
| Experiment/evaluation | `datasets/`, `evaluation/`, `scripts/`, `pages/8_Offline Trace Replay.py` | Dataset handling, scoring, training/evaluation, replay of stored traces |

## Application request sequence

```mermaid
sequenceDiagram
  actor U as User
  participant C as Streamlit Chat
  participant S as execute_prompt
  participant A as HTTP adapter
  participant R as Configured remote service
  participant D as SQLite
  U->>C: submit prompt
  C->>S: prompt + automatic mode + request ID
  S->>S: validate length and mode
  S->>A: inspect status
  A->>R: GET /api/system/status
  R-->>A: availability and capabilities
  S->>D: persist user message/run state
  S->>A: run(prompt, mode, request_id)
  A->>R: POST /api/inference/run
  R-->>A: response + metrics
  A-->>S: normalized result
  S->>D: persist actual response/details
  S-->>C: execution result or typed error
  C-->>U: answer, status, or failure
```

The status check occurs before the prompt input is enabled in the UI, and the service checks again at execution time. The database boundary and exact ordering should be read from current `service.py`, because persistence behavior is part of error semantics.

## API surface

The implemented FastAPI routes include `/health`, `/api/system/status`, `/api/inference/run`, `/api/settings/inference` (GET/PUT), `/api/experiments` (GET/POST), `/api/experiments/{id}`, `/api/analytics/summary`, and `/api/exports/experiments`. Request-ID middleware helps correlate API logs. It does not add authentication.

## Adapter versus provider

`InferenceAdapter` is the application-facing contract for an inference service. `RemoteHTTPAdapter` calls the configured service endpoints. `ProviderAdapter` and `OpenAICompatibleProvider` are a lower-level provider building block with status, model listing, and completion. They are separate abstractions and the latter is not called by the research router. More providers require explicit integration, authentication handling, model/capability normalization, timeout behavior, and tests.

## Research decision concept

Research begins with a BASE result. The router state is built from information available before escalation: question features, base-answer features, token counts, latency, GPU/resource telemetry, and a semantic question embedding. Candidate actions include STOP and, depending on dataset, REASON or RETRIEVE. Research experiments estimate the incremental quality gain of an action and compare it with a cost penalty. The current `robustcompute/routing/router.py` and `baselines.py` files are empty in this repository; training scripts/artifacts and replay exist, but they do not amount to an online orchestration API.

## Data and trust boundaries

- Browser/UI to app: local app input; no user identity layer.
- App to configured HTTP service: prompt and request metadata; protect the token and use TLS for non-local services.
- App to SQLite: local messages, settings, and execution records; `.gitignore` excludes application DB files.
- Research data: repository includes datasets, traces, embeddings, models, and result files. Confirm licensing/size/privacy before distributing elsewhere.
- Research replay: reads artifacts; it should not be treated as a service sandbox or security boundary.

## Scalability and production gaps

Single-user SQLite, synchronous Streamlit/API paths, no auth or tenant scoping, no bundled inference service, no live router integration, and locally loaded model weights are important constraints. A production path would need identity/authorization, secret management, storage migrations and a server database, background jobs for slow inference, service health/observability, bounded queues/rate limits, and explicit router/provider integration. Add these only as actual scoped work; do not imply they already exist.
