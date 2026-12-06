# 9. Learning Plans

## Seven-day plan (about 60-90 minutes daily)

| Day | Focus | Output |
|---|---|---|
| 1 | Read project mastery, README and ownership notes | Deliver the 30-second pitch without overclaiming |
| 2 | Trace `app.py` and Chat submission | Draw the UI flow and explain readiness gating |
| 3 | Read application service and inference adapter | Explain validation, status, success and error paths |
| 4 | Read DB and API modules | Name tables/routes; explain local single-user limitations |
| 5 | Read Task/Result/StateBuilder and three actions | Explain BASE, STOP, REASON, RETRIEVE |
| 6 | Read one training script and replay page | Explain train/validation/test and oracle limits |
| 7 | Review question bank and debugging cases | Record a five-minute demo and correct inaccuracies |

## Fourteen-day plan (about one hour daily)

| Day | Focus |
|---|---|
| 1 | Python dataclasses, protocols, type hints |
| 2 | HTTP/JSON, status codes, timeouts and request IDs |
| 3 | Streamlit navigation, reruns, session state |
| 4 | Chat page behavior; manually trace a disabled and enabled state |
| 5 | Service input validation and exception translation |
| 6 | Inference adapter and provider adapter distinction |
| 7 | SQLite schema, transactions and test fixtures |
| 8 | FastAPI routes, Pydantic schemas, Uvicorn |
| 9 | Task/ActionResult/InferenceContext and action execution |
| 10 | StateBuilder, leakage prevention, uncertainty features |
| 11 | GSM8K/HotpotQA scoring and data split files |
| 12 | Ridge/logistic regression pipeline and gain/cost utility |
| 13 | Trace replay, telemetry and measurement limits |
| 14 | Mock interview, debugging scenario, 90-second pitch |

## A practical daily drill

1. Read one module with its caller and tests.
2. Close the file and explain the input, output, side effects, and failure modes aloud.
3. Reopen it and correct every unsupported statement.
4. Write one test question and answer in your own words.
5. Finish by stating one thing the code does not do.

## Interview readiness checklist

- Can draw UI -> service -> adapter -> remote endpoint -> SQLite?
- Can state why Chat is disabled when no service is available?
- Can explain the distinction between an adapter and a connected provider/router?
- Can explain state leakage and why ground truth cannot be a routing feature?
- Can give one limitation of GSM8K/HotpotQA scope and metric?
- Can distinguish actual incremental action cost from proxy/normalization?
- Can explain teammate/application ownership accurately?
- Can answer “what happens when the remote endpoint times out?”
- Can point to files and tests instead of relying on memory?
