# Software contribution notes for the research team

This is a factual contribution summary, not a paper claim. Report only implementation details and experimental results the research team can verify.

## Application contribution

The application layer provides a Streamlit chat and settings experience, persistent local conversations, an optional FastAPI application API, SQLite application-run storage, a normalized orchestration-service boundary, and a provider adapter building block. Research destinations are grouped separately from ordinary chat. Existing offline trace replay is preserved.

## Important integration boundary

This work does not implement the routing algorithm or connect it end-to-end to arbitrary prompts. The repository currently lacks a general prompt-to-task/router/action orchestration callable from the app. The research team must expose that integration and map task inputs, candidate capabilities, route choice, execution, and normalized results. The chat UI sends `automatic` only after the service advertises support. The OpenAI-compatible provider helper is not connected to that router.

## Reproducibility and metrics

Each application request can record identifiers, UTC time, prompt, mode, service-reported model/route, response, supplied metrics, metadata, and status. Local SQLite is not a multi-user deployment database. Reproducibility depends on the integration recording model and router revisions, runtime settings, dataset version, hardware, and metric definitions. The app cannot infer missing provenance.

Metrics shown for a live request come from the service. Their measured or estimated provenance is shown only when the service supplies it; otherwise provenance is marked unspecified. Offline trace replay shows existing recorded research data and does not execute new inference.

## Claims requiring experiments

Accuracy/F1, latency changes, token savings, memory use, GPU utilization, energy savings, statistical significance, generalization, and baseline-versus-adaptive comparisons require actual controlled experiments. Include dataset split, sample count, model/router versions, hardware, repetitions, uncertainty intervals, and metric definitions. Application code is not evidence of model performance.

## Ownership

Application UI, API boundary, persistence, provider integration architecture, tests, exports, and documentation are application engineering contributions. Router algorithm, Qwen implementation, model execution internals, dataset processing, research evaluation, and experimental conclusions remain teammate-owned.
