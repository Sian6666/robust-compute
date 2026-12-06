# Software architecture

## Product structure

```mermaid
flowchart TD
  User --> Chat[Streamlit chat]
  Chat --> App[Application service]
  App --> API[Remote orchestration service contract]
  API --> Router[Research team's routing and action orchestration]
  Router --> Providers[Provider adapters: Qwen, compatible APIs, others]
  Providers --> Result[Normalized response and optional measurements]
  Result --> App
  App --> DB[(Local SQLite: chats and application runs)]
  Research[Research tools] --> DB
  Replay[Offline trace replay] --> Traces[Existing traces and artifacts]
```

The arrows through the remote orchestration service are a target integration contract, not a completed connection to the teammate's router. Today the app can persist chats and can call a configured service implementing the contract. It cannot perform the route selection by itself.

## Application layers

- `app.py` defines visible navigation for Chat and Settings. Research and the preserved Trace replay are registered as hidden navigation pages and linked from a collapsed section in Settings.
- `app_pages/chat.py` renders persisted conversation history and calls only the `automatic` mode. It disables prompt submission if the service is unavailable or does not advertise that mode.
- `app_pages/settings.py` stores a service URL locally or reads it from the process environment. Secrets are environment-only.
- `app_pages/research.py` exposes actual saved application records and links to replay. It does not claim to run dataset evaluation.
- `robustcompute/application/service.py` validates and normalizes prompt execution, records actual outcomes, and does not fabricate a response.
- `robustcompute/application/inference.py` provides the vendor-neutral orchestration adapter boundary and a remote HTTP client.
- `robustcompute/application/providers.py` provides an OpenAI-compatible provider building block. It is not currently connected to the research router.
- `robustcompute/application/database.py` stores conversations, messages, settings, and application-run records in local SQLite.
- `robustcompute/application/api.py` exposes optional FastAPI endpoints. The Streamlit UI can call the remote orchestration service directly; the API is not required to run the dashboard.

## Provider contract and routing ownership

The frontend sends prompt, request ID, and mode to an orchestration integration. That integration owns task normalization, router inputs, route selection, provider invocation, and standardized response mapping. Provider adapters expose capability/status, model listing, validation, and inference operations as appropriate for their implementation. A provider is eligible for adaptive routing only when the research router has a real capability mapping and measured inputs; plugging in an API alone does not make it routable.

The app supports the normalized status and inference contract in [inference-adapter.md](inference-adapter.md). The repository does not currently implement the arbitrary-prompt orchestration needed to call `robustcompute`'s research components end-to-end. Do not import or instantiate `LocalLLM` in app startup: it loads model weights, and the laptop should not run Qwen locally.

## Persistence, replay, and metrics

SQLite is local at `data/application/experiments.sqlite3` by default (`ROBUSTCOMPUTE_DB` overrides the path). Conversation prompts and responses are stored there. Do not use this unauthenticated app with sensitive prompts or expose it publicly. Original trace and result files are read-only inputs to the preserved replay page.

Metrics are accepted only when returned by an adapter. The service may label each metric's provenance; otherwise the UI says the provenance is unspecified. Missing metrics remain missing. Offline replay retains its recorded/estimated labels and is not presented as new inference.

## Limits

Research links are visually de-emphasized but do not protect those pages. There is no authentication, authorization, multi-user database, general-purpose dataset runner, or complete live router integration. The UI and adapter boundary are usable software structure, but live chat remains dependent on the teammate-owned orchestration implementation. Research code, algorithms, datasets, and results are outside the application layer's ownership.
