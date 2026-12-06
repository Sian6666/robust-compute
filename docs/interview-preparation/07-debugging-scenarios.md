# 7. Debugging Scenarios

Use a stable method: reproduce, identify the boundary, inspect logs/state, form one hypothesis, test the smallest change, and add a regression test. Do not jump straight to changing the model.

## Chat input is disabled

**Inspect:** `app_pages/chat.py` status result, configured URL, and `available`/`automatic` fields. **Likely causes:** no inference service configured, service unreachable, status response malformed, or `automatic` absent. **Action:** check `/api/system/status` from the same machine and verify adapter configuration. **Do not:** fake-enable the button or fabricate a response. App design intentionally blocks a request that cannot be served.

## Prompt submits but no answer appears

Check conversation ID, generated request ID, app-service exception, adapter timeout, and persisted run state. Distinguish request failure from successful inference with a rendering problem. Inspect SQLite only after stopping/closing the running app; avoid manually editing live DB records. Use a fake adapter in a unit test to isolate app flow.

## 503 versus 422 versus 502/504

- **503:** service reports inference unavailable.
- **422:** requested mode is unsupported or input validation failed.
- **502:** remote response/transport failure or invalid upstream result.
- **504:** timeout.

Find the exception translation in `application/service.py`; verify the UI and API preserve the useful message without exposing tokens.

## Remote adapter URL is rejected

Inspect URL parser and validation in `application/inference.py`: scheme, host, base path/trailing slash, and endpoint concatenation. Avoid accepting arbitrary malformed schemes. For production deployment, also consider SSRF allowlists; configuration should not let untrusted users select internal hosts.

## Status says ready but request fails

Status is only a point-in-time capability check. Compare advertised mode, auth, route availability, request schema, timeout, and actual response schema. Add a contract test that exercises both status and inference endpoints. Do not assume health implies model weights are loaded unless the service reports that explicitly.

## SQLite “database is locked” or missing table

Confirm DB path, process count, schema initialization, transaction lifetime, and whether WAL sidecar files are present. Keep transactions short and ensure connection cleanup in `database.py`. Do not commit a live DB or delete a database before making a backup. Multi-process production traffic may need a server database.

## Duplicate chat messages after rerun

Trace Streamlit session state and button/form semantics; check if submission code runs twice and whether request IDs are reused correctly. Separate UI event idempotency from DB transaction atomicity. Add a regression test for one user submission producing one user record and one run.

## Research metric changes unexpectedly

Pin model/dataset version, prompt, split seed, scorer, token limits, and hardware. Re-run an always-action baseline; inspect per-task rows, not only averages. Check normalization and missing outcomes. Do not compare metrics from different data/splits as if they are a single controlled result.

## Retrieval returns irrelevant passages

Inspect supplied HotpotQA `metadata["context"]`, paragraph construction, embedding model, vector normalization, FAISS index metric, `top_k`, and retrieved scores. The current retriever searches the example's supplied context; it is not web search. Evaluate retrieval recall separately from answer generation.

## Router has excellent validation results but fails on new data

Check split leakage, dataset shift, task classifier errors, unavailable action supervision, small sample size, imputation/scaling, and whether the deployed feature schema matches training. Compare to fixed-action baselines and report confidence intervals. The offline joblib artifact is not a production serving package by itself.

## CUDA timing is implausibly low

CUDA launches are asynchronous. Synchronize before start and after end; distinguish CUDA event duration from wall latency. Verify event placement, warmup, batching, and CPU preprocessing. GPU sampled power/utilization can be noisy and should include measurement cadence/provenance.

## Model loading fails on Windows

Check Python/PyTorch/Transformers version compatibility, CUDA runtime/driver, disk space, model access, network/cache, and configured `device`. The app shell does not need local model weights, but constructing `LocalLLM` does. Reduce memory pressure only as a measured experiment and never silently claim CPU/GPU parity.

## PDF has missing glyphs or clipped tables

Render pages with `pdftoppm`; inspect output images at 100%. Use embedded Unicode fonts, paragraph wrapping, repeat table headers, reasonable margins, and page breaks. Verify extracted text and page count after regeneration.

## Git publishing says non-fast-forward

Fetch first, inspect ahead/behind and `git log --graph`, create a local backup ref, then integrate the remote change without force push. Keep the documentation diff isolated. If ancestry or branch protection is unclear, open a PR and stop before bypassing checks.
