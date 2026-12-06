# 5. Technologies

| Technology | Role in this project | Interview note |
|---|---|---|
| Python 3.10+ | App, API, research and scripts | Main implementation language; use typing/dataclasses where present. |
| Streamlit | Local web UI | Page navigation, chat interaction, settings and trace replay. Streamlit reruns scripts after interaction; session state is used where needed. |
| FastAPI | JSON API | Typed request/response routes and generated OpenAPI docs. Runs through Uvicorn. |
| SQLite | Local persistence | Simple file database for messages, settings, experiments/runs. Single-user/local scale; not a hosted tenant database. |
| `urllib` | HTTP adapters | Standard-library request path in the OpenAI-compatible adapter; avoids requiring a provider SDK. |
| Hugging Face Transformers | Local research LLM loading/generation | `LocalLLM` loads tokenizer/model when instantiated; not required to start the lightweight app shell. |
| PyTorch | Tensor/model execution and uncertainty math | Selects CUDA when available unless device is specified. |
| Sentence Transformers | Semantic embeddings | Used by state features and retrieval. Model weights may need download/cache. |
| FAISS | Dense vector search | Inner-product index over normalized vectors approximates cosine similarity; current retrieval searches task-provided passages. |
| scikit-learn | Ridge, logistic regression, preprocessing and CV | Offline research training/evaluation; imputation/scaling pipelines are persisted in joblib artifacts. |
| NumPy / pandas | Numeric arrays and trace/data tables | Used for features, data joining, decisions and CSV I/O. |
| joblib | Persist fitted research models | Loading joblib is only safe for trusted artifacts; it is not the application database. |
| pytest | Tests | App tests use fake adapters and temporary SQLite; research tests can require heavy dependencies/data. |
| PowerShell | Windows launch scripts | Runs local Streamlit and API. API binds to loopback by default. |

## Install profiles

- `requirements-app.txt`: UI/API and CSV data dependencies for the lightweight application.
- `requirements-test.txt`: app requirements plus pytest and `datasets` for tests.
- `requirements.txt`: research dependencies (includes NumPy and Sentence Transformers); the full model/research environment may need Torch, Transformers, FAISS and dataset extras depending on the selected experiment.

Do not imply one `pip install` gives a tested GPU research environment across machines. CUDA/PyTorch compatibility and model/data downloads depend on hardware and versions.

## Why use a remote-service boundary?

The app can remain lightweight while inference runs elsewhere. A protocol also isolates UI/service logic from transport details. But an interface alone does not give compatibility: each service must match the expected endpoints, status capability names, request/response schema, auth, timeout and error semantics. The app's HTTP adapter is not itself a provider router.

## Local Windows start

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
.\run_dashboard.ps1
```

Start API separately with `.
un_api.ps1`. Set `ROBUSTCOMPUTE_DB` or `ROBUSTCOMPUTE_REMOTE_INFERENCE_URL` in the process environment when needed. An optional `ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN` is used for a remote endpoint; do not commit it.
