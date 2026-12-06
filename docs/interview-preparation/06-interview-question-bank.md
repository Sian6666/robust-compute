# 6. Interview Question Bank

Each item includes a short sample answer, the reasoning behind it, a code anchor, a trade-off, a follow-up, and a pitfall. Expand the sample answer aloud using the source walkthrough; do not memorize it word-for-word.

## Level 1 - Explain the project

### 1. What is RobustCompute?
**Sample answer:** A research project about choosing inference effort under quality and resource constraints, plus an application layer for chat, settings, persistence, and remote-service integration. **Reasoning:** There are distinct research and product tracks. **Code:** `app.py`, `robustcompute/application/`, `scripts/`. **Trade-off:** usability shell versus unfinished live orchestration. **Follow-up:** Which path is live? **Pitfall:** Claiming the application currently routes prompts adaptively.

### 2. What problem does it try to solve?
**Sample answer:** A fixed inference path may spend too much or too little work; action choice may balance expected quality gain against cost. **Reasoning:** More tokens or retrieval can help but use resources. **Code:** training scripts compute gain and cost utility. **Trade-off:** quality versus latency/resource use. **Follow-up:** What cost is modeled? **Pitfall:** Saying it guarantees lower cloud bills.

### 3. Who is the target user of the app?
**Sample answer:** A local user exploring the chat and recorded research runs. **Reasoning:** The UI is a lightweight project workspace. **Code:** `app_pages/chat.py`, `research.py`. **Trade-off:** simple local access versus no identity or roles. **Follow-up:** Is it multi-user? **Pitfall:** Presenting collapsed tools as private.

### 4. What did you personally build?
**Sample answer:** The Streamlit application, FastAPI layer, adapter boundary, settings/persistence flows, tests, Windows scripts, and application docs. **Reasoning:** These are software-engineering contribution areas. **Code:** `app_pages/`, `robustcompute/application/`, `run_*.ps1`. **Trade-off:** integration groundwork versus completed router service. **Follow-up:** Name one design choice. **Pitfall:** Taking ownership of teammate research results.

### 5. What did your teammate build?
**Sample answer:** The original ML/research work, including model/action experiments, data/traces, router training/evaluation, and artifacts. **Reasoning:** The project has separate contribution tracks. **Code:** `robustcompute/models/`, `actions/`, `scripts/`, research artifacts. **Trade-off:** preserved research versus app integration still needed. **Follow-up:** What is the evidence? **Pitfall:** Guessing authorship without checking Git/contribution notes.

### 6. What works end to end today?
**Sample answer:** The app flow works when a conforming remote inference service is configured; the service validates, forwards, and stores real outcomes. Offline replay reads recorded data. **Reasoning:** No default inference service is bundled. **Code:** `application/service.py`, `inference.py`. **Trade-off:** portable boundary versus extra service dependency. **Follow-up:** What does local startup provide? **Pitfall:** Saying out-of-box Chat calls Qwen.

### 7. What does “robust” mean in this project?
**Sample answer:** It is the project name and research motivation around choosing actions under varied task/resource conditions; it is not a formal robustness guarantee. **Reasoning:** Repository behavior must define claims. **Code:** README and router experiments. **Trade-off:** broad ambition versus measured scope. **Follow-up:** How would you define robustness? **Pitfall:** Claiming adversarial guarantees without tests.

### 8. What is the hardest boundary to explain?
**Sample answer:** The provider/app adapter exists, but it is not connected to the teammate's research router. **Reasoning:** Separate modules do not imply integration. **Code:** `application/providers.py` versus empty `routing/router.py`. **Trade-off:** clean seam versus missing bridge. **Follow-up:** What bridge is needed? **Pitfall:** Equating an interface with a working integration.

### 9. Why is the app useful if live routing is absent?
**Sample answer:** It provides user flows, persistence, configuration, API contracts, and a place to integrate a separately hosted service; replay provides recorded research visibility. **Reasoning:** Product foundation has value but scoped utility. **Code:** UI, API, DB and replay page. **Trade-off:** usable shell versus incomplete inference. **Follow-up:** Who can use it now? **Pitfall:** Overselling it as a finished AI product.

### 10. What would you improve first?
**Sample answer:** Define and test a typed router-service contract, then connect one supported task/action path end to end. **Reasoning:** This closes the most important functional gap. **Code:** service adapter and research task/action APIs. **Trade-off:** one reliable path before broad provider coverage. **Follow-up:** What success metric? **Pitfall:** Starting with cosmetic features before integration correctness.

## Level 2 - Architecture

### 11. Describe the main architecture.
**Sample answer:** Streamlit UI calls the application service, which checks an adapter and forwards to a remote service; SQLite stores local state, while research/replay is a separate path. **Reasoning:** These boundaries isolate UI, use case, transport, and persistence. **Code:** `application/` modules. **Trade-off:** modularity versus more contracts. **Follow-up:** Where does routing occur? **Pitfall:** Drawing the intended router link as completed.

### 12. What is the application service responsible for?
**Sample answer:** Prompt validation, readiness/mode checks, adapter invocation, response validation, error mapping, and persistence. **Reasoning:** It owns the use case independent of UI. **Code:** `robustcompute/application/service.py`. **Trade-off:** central logic versus service growth. **Follow-up:** Why not place this in Streamlit? **Pitfall:** Putting model training responsibilities here.

### 13. Why use an adapter protocol?
**Sample answer:** It lets application logic depend on a small contract instead of HTTP details and enables fake adapters in tests. **Reasoning:** Dependency inversion improves testability. **Code:** `application/inference.py`. **Trade-off:** indirection and contract maintenance. **Follow-up:** Does it make providers interchangeable automatically? **Pitfall:** Saying yes without capability/schema mapping.

### 14. What is the difference between a provider and inference adapter here?
**Sample answer:** The app adapter calls the expected inference service; the provider adapter is a building block for provider-style model APIs. They are separate. **Reasoning:** Distinct abstraction levels. **Code:** `inference.py`, `providers.py`. **Trade-off:** reusable layers versus disconnected pieces. **Follow-up:** Which invokes the research router? **Pitfall:** Conflating both interfaces.

### 15. Why have a FastAPI backend as well as Streamlit?
**Sample answer:** The API exposes service operations to HTTP clients and gives a clean backend surface; Streamlit provides the human UI. **Reasoning:** UI and backend contracts have different consumers. **Code:** `application/api.py`. **Trade-off:** extra deployment surface. **Follow-up:** Is the API authenticated? **Pitfall:** Assuming API existence means production hardening.

### 16. Why SQLite?
**Sample answer:** It is simple local persistence without a separate database server. **Reasoning:** Fits a lightweight single-user prototype. **Code:** `application/database.py`. **Trade-off:** easy setup versus concurrency/scale limits. **Follow-up:** When would you migrate? **Pitfall:** Calling it production multi-tenant storage.

### 17. What is persisted?
**Sample answer:** Conversations, messages, settings, and experiment/run records. **Reasoning:** Lets the UI show history and actual executions. **Code:** database schema and service methods. **Trade-off:** local convenience versus privacy/retention responsibilities. **Follow-up:** Are DB files committed? **Pitfall:** Treating local records as analytics-safe by default.

### 18. What are the primary application boundaries?
**Sample answer:** UI, application use case, remote inference adapter, API transport, and database. **Reasoning:** Each has a focused responsibility. **Code:** `app_pages/`, `service.py`, `inference.py`, `api.py`, `database.py`. **Trade-off:** seams need contracts. **Follow-up:** Where are errors translated? **Pitfall:** Duplicating business logic in routes and pages.

### 19. What is offline trace replay?
**Sample answer:** A view/analysis path over existing recorded traces and outcomes. **Reasoning:** It visualizes past experiment data. **Code:** `pages/8_Offline Trace Replay.py`. **Trade-off:** reproducible inspection versus no new inference. **Follow-up:** Can replay validate a live service? **Pitfall:** Calling it online inference.

### 20. What would production architecture need?
**Sample answer:** Authentication, authorization, secret controls, a scalable DB, background inference for slow work, observability, rate limits, and a live router contract. **Reasoning:** Current local prototype omits these. **Code:** gaps span API/deployment. **Trade-off:** operational complexity versus reliability/security. **Follow-up:** What is the first risk? **Pitfall:** Claiming the current local API is internet-ready.

## Level 3 - UI and API behavior

### 21. Why is Chat disabled when no service is ready?
**Sample answer:** To prevent sending a prompt when no adapter reports availability and `automatic` capability. **Reasoning:** Honest failure beats fake success. **Code:** `app_pages/chat.py`. **Trade-off:** safety/clarity versus user can't explore chat offline. **Follow-up:** How is readiness checked? **Pitfall:** Enabling it with a placeholder answer.

### 22. What does Settings configure?
**Sample answer:** The inference-service endpoint URL; the token is read from environment configuration. **Reasoning:** URLs are ordinary config while secrets should remain outside UI/repository. **Code:** `app_pages/settings.py`, `inference.py`. **Trade-off:** simple local config versus centralized secret management. **Follow-up:** Where set token? **Pitfall:** Storing credentials in SQLite or Git.

### 23. What happens on submit?
**Sample answer:** The UI supplies prompt, automatic mode, and request ID to the application service; validated requests go through the adapter and outcomes are persisted. **Reasoning:** Service centralizes execution. **Code:** `chat.py`, `execute_prompt`. **Trade-off:** synchronous simplicity versus long request blocking. **Follow-up:** Timeout behavior? **Pitfall:** Assuming direct local model call.

### 24. Why use request IDs?
**Sample answer:** They correlate UI/API requests with logs and stored run details. **Reasoning:** Makes failures traceable across boundaries. **Code:** chat flow and API middleware. **Trade-off:** extra metadata versus operational value. **Follow-up:** Are they idempotency keys? **Pitfall:** Claiming deduplication without a uniqueness check.

### 25. What does `/api/system/status` mean?
**Sample answer:** It reports service readiness/capabilities used by the app adapter. **Reasoning:** UI needs to know whether a mode is accepted. **Code:** `api.py`, adapter status. **Trade-off:** status can become stale. **Follow-up:** Does it prove model quality? **Pitfall:** Treating readiness as success guarantee.

### 26. What does `/api/inference/run` expect?
**Sample answer:** The prompt, mode, request metadata, and a response with string content plus metrics according to the adapter contract. **Reasoning:** Service validates returned shape. **Code:** `inference.py`, API schemas. **Trade-off:** strict schema versus provider variation. **Follow-up:** What if metrics are missing? **Pitfall:** Inventing undocumented fields.

### 27. Why expose experiment endpoints?
**Sample answer:** To list/create/fetch run records, summarize analytics, and export CSV. **Reasoning:** Research results and application records need retrieval. **Code:** API experiment and export routes. **Trade-off:** convenience versus access control risk. **Follow-up:** Are these endpoints public? **Pitfall:** Assuming a route is protected because it is local.

### 28. How does the UI organize research tools?
**Sample answer:** Chat and Settings are primary; research links sit under a collapsed project-tools section. **Reasoning:** Focus the everyday flow. **Code:** `app.py`, settings/research page. **Trade-off:** less clutter versus discoverability. **Follow-up:** Is this privacy? **Pitfall:** Saying hidden means inaccessible.

### 29. What happens if the upstream returns malformed JSON/data?
**Sample answer:** The service validates the expected fields and maps contract failure to an upstream error; it records a failed run rather than a synthetic response. **Reasoning:** Boundary validation protects app state. **Code:** `service.py`, adapter. **Trade-off:** strictness may reject provider-specific extras. **Follow-up:** How would you observe it? **Pitfall:** Returning raw malformed data to UI.

### 30. Why separate HTTP route handlers from business logic?
**Sample answer:** Routes should translate HTTP schemas/statuses while reusable service logic handles the use case. **Reasoning:** The same behavior can serve UI and API. **Code:** `api.py`, `service.py`. **Trade-off:** more files/contracts. **Follow-up:** How test service without HTTP? **Pitfall:** Writing all logic inside route functions.

## Level 4 - Errors, persistence, and security

### 31. Explain 503, 422, 502, and 504 in this app.
**Sample answer:** Unavailable, invalid/unsupported request, upstream failure, and timeout respectively. **Reasoning:** Distinct causes need different remediation. **Code:** `service.py`. **Trade-off:** meaningful errors versus mapping complexity. **Follow-up:** What response should UI show? **Pitfall:** Treating every error as “model failed.”

### 32. How are overlong prompts handled?
**Sample answer:** Service rejects empty prompts and prompts beyond 20,000 characters before upstream execution. **Reasoning:** Bound input and fail predictably. **Code:** `execute_prompt`. **Trade-off:** protecting service versus rejecting legitimate long context. **Follow-up:** Why that limit? **Pitfall:** Claiming it equals model token limit.

### 33. How would you avoid leaking the remote token?
**Sample answer:** Keep it in an environment secret, never render/log it, and use TLS to remote endpoints. **Reasoning:** Credentials must not enter UI or source. **Code:** `inference.py`, Settings and `.gitignore`. **Trade-off:** local setup burden versus safer handling. **Follow-up:** What about hosted deployment? **Pitfall:** Putting token in URL/query string.

### 34. Is the application secure for multiple public users?
**Sample answer:** No; it has no authentication, authorization, tenant isolation, or production hardening. **Reasoning:** Local app assumptions do not protect a public service. **Code:** API has no auth middleware. **Trade-off:** setup simplicity versus exposure. **Follow-up:** First controls? **Pitfall:** Claiming a collapsed menu is access control.

### 35. How would you debug SQLite locking?
**Sample answer:** Check open connections, transaction duration, process count, DB path and WAL state; keep transactions short and evaluate a server DB if concurrent. **Reasoning:** SQLite serializes writes. **Code:** `database.py`. **Trade-off:** simple file store versus concurrent workload. **Follow-up:** How preserve records? **Pitfall:** Deleting the DB to clear the error.

### 36. How do tests isolate persistence?
**Sample answer:** App tests use temporary SQLite locations and fake adapters. **Reasoning:** Deterministic tests avoid user data and network/model dependencies. **Code:** `tests/test_application.py`. **Trade-off:** fast unit confidence versus not proving actual provider integration. **Follow-up:** What contract test next? **Pitfall:** Calling fake-adapter tests end-to-end model tests.

### 37. What is an SSRF risk in configurable URLs?
**Sample answer:** If untrusted users can set a URL, the server might be tricked into requesting internal services. **Reasoning:** Server-side HTTP clients can reach private networks. **Code:** remote URL config. **Trade-off:** flexible endpoint versus allowlisting. **Follow-up:** Mitigation? **Pitfall:** Treating URL validation as full SSRF defense.

### 38. How do you prevent duplicate submissions?
**Sample answer:** Test Streamlit event handling and persistence; if required, make request ID idempotent with a database uniqueness rule. **Reasoning:** UI reruns and retries can repeat effects. **Code:** chat/session state and DB schema. **Trade-off:** robust retries versus state complexity. **Follow-up:** Is current request ID idempotent? **Pitfall:** Assuming correlation ID prevents duplicates.

### 39. What data should not be committed?
**Sample answer:** API tokens, secrets, local application DB, virtual environments, caches, and unnecessary generated artifacts. **Reasoning:** Security, privacy, and repository hygiene. **Code:** `.gitignore`. **Trade-off:** reproducible artifacts versus size/licensing/privacy. **Follow-up:** How audit history? **Pitfall:** Assuming ignored means already untracked.

### 40. How should errors be logged?
**Sample answer:** Include request ID, boundary, safe error class and timing; redact prompts/secrets unless explicit privacy policy allows content logging. **Reasoning:** Diagnose without leaking sensitive input. **Code:** request middleware and service. **Trade-off:** observability versus data minimization. **Follow-up:** What metrics? **Pitfall:** Logging authorization headers.

## Level 5 - Research concepts

### 41. What is the BASE action?
**Sample answer:** The initial short inference used as a starting answer and reference for escalation. **Reasoning:** The router observes its answer and resource data before another choice. **Code:** `actions/base_inference.py`, `HotpotBaseInference`. **Trade-off:** cheap initial pass versus potentially weak result. **Follow-up:** Which dataset does BaseInference support? **Pitfall:** Calling BASE itself a learned routing action.

### 42. What is STOP?
**Sample answer:** Keep the BASE answer and do no additional inference. **Reasoning:** It saves incremental work after BASE has already happened. **Code:** `actions/stop.py`. **Trade-off:** low extra cost versus missed quality gain. **Follow-up:** Does total request cost become zero? **Pitfall:** Forgetting BASE cost is sunk but nonzero.

### 43. What is REASON?
**Sample answer:** Run a longer reasoning prompt, with larger token limit, then score output. **Reasoning:** More generation may improve some answers. **Code:** `actions/reason.py`, `hotpot_reason.py`. **Trade-off:** possible quality gain versus latency/tokens. **Follow-up:** Are prompts/scorers shared? **Pitfall:** Claiming reasoning always improves answers.

### 44. What is RETRIEVE?
**Sample answer:** Embed supplied HotpotQA context paragraphs, retrieve top passages, and answer using them. **Reasoning:** Evidence may help multi-hop questions. **Code:** `actions/retrieve.py`, `dense_retriever.py`. **Trade-off:** evidence support versus retrieval latency/errors. **Follow-up:** Does it search the web? **Pitfall:** Saying it fetches arbitrary external documents.

### 45. What is a routing state?
**Sample answer:** Features available after BASE and before choosing an escalation. **Reasoning:** A deployable decision cannot rely on future outcomes. **Code:** `state/state_builder.py`. **Trade-off:** richer signal versus feature cost/leakage risk. **Follow-up:** Give feature examples. **Pitfall:** Including ground truth or reason quality.

### 46. What is action gain?
**Sample answer:** An escalation's scored quality minus BASE quality for that task. **Reasoning:** It estimates incremental benefit, not absolute quality. **Code:** scripts compute `reason_quality - base_quality` and similar. **Trade-off:** simple target versus noisy scorer and counterfactual data need. **Follow-up:** How predict it? **Pitfall:** Confusing gain with inference cost.

### 47. What does lambda do?
**Sample answer:** It controls how much normalized incremental cost is penalized in utility. **Reasoning:** It moves the policy along quality-cost trade-offs. **Code:** training scripts. **Trade-off:** policy sensitivity to chosen cost scale. **Follow-up:** How select lambda? **Pitfall:** Comparing lambda values without units/context.

### 48. Why might a router learn STOP?
**Sample answer:** Predicted improvement may not exceed the cost penalty. **Reasoning:** Extra work is only selected when predicted utility wins. **Code:** utility argmax includes zero STOP utility. **Trade-off:** conserve resources versus leave quality on the table. **Follow-up:** What if gains are miscalibrated? **Pitfall:** Equating STOP with a correct answer.

### 49. What is an oracle baseline?
**Sample answer:** Retrospectively pick the best observed action using actual outcomes. **Reasoning:** It estimates an upper bound. **Code:** evaluation result matrix maxima. **Trade-off:** informative ceiling versus impossible online knowledge. **Follow-up:** Why not deploy it? **Pitfall:** Reporting oracle as router performance.

### 50. Why are two datasets used?
**Sample answer:** GSM8K provides math problems and HotpotQA multi-hop QA, which have different action needs. **Reasoning:** Task mix tests whether decisions vary by task family. **Code:** dataset adapters, scorers, unified script. **Trade-off:** breadth versus small/specific samples. **Follow-up:** Does support generalize to all tasks? **Pitfall:** Claiming broad benchmark coverage.

## Level 6 - Models, features, and evaluation

### 51. How does StateBuilder create features?
**Sample answer:** It concatenates a normalized MiniLM question embedding with structured question, BASE answer, token, timing, and GPU telemetry features. **Reasoning:** Mix semantic and observable runtime signal. **Code:** `state/state_builder.py`. **Trade-off:** richer features require model and telemetry. **Follow-up:** Which are available before BASE? **Pitfall:** Calling all features free or pre-request.

### 52. How do you avoid leakage?
**Sample answer:** Only use pre-decision data; exclude ground truth, action output, and counterfactual gain from features. **Reasoning:** Otherwise test-time policy sees future information. **Code:** StateBuilder docstring and script feature columns. **Trade-off:** less information versus realistic deployment. **Follow-up:** How audit? **Pitfall:** Using a score column because it boosts accuracy.

### 53. Why use Ridge regression?
**Sample answer:** It predicts numeric action gain with a linear model and L2 regularization. **Reasoning:** Simple baseline can work with limited data and correlated features. **Code:** `Ridge(alpha=10.0)` pipelines. **Trade-off:** interpretable/simple versus limited nonlinear patterns. **Follow-up:** What alternatives? **Pitfall:** Calling it a neural router.

### 54. Why preprocess numeric features?
**Sample answer:** Median imputation handles missing values and scaling puts features on comparable ranges. **Reasoning:** Linear models can be sensitive to scale and missing data. **Code:** sklearn pipeline. **Trade-off:** fitted preprocessing must be preserved with model. **Follow-up:** Why fit only training? **Pitfall:** Preprocessing before split and leaking statistics.

### 55. What is the unified router experiment?
**Sample answer:** It classifies GSM8K versus HotpotQA, predicts REASON gain and Hotpot retrieval gain, then selects among STOP/REASON/RETRIEVE with masks. **Reasoning:** Action availability depends on task. **Code:** `train_unified_router.py`. **Trade-off:** broader action matrix versus added classifier errors. **Follow-up:** What was unevaluable? **Pitfall:** Describing as a deployed service.

### 56. Why use out-of-fold task probabilities?
**Sample answer:** The development gain model uses probabilities produced on held-out folds rather than in-sample classifier predictions. **Reasoning:** Reduces optimistic leakage from the classifier. **Code:** `cross_val_predict(..., method="predict_proba")`. **Trade-off:** cleaner training signal versus extra computation. **Follow-up:** Is it nested evaluation? **Pitfall:** Claiming all leakage concerns are solved.

### 57. Why can RETRIEVE be masked?
**Sample answer:** Retrieval outcome supervision was collected only for HotpotQA, so unsupported GSM8K retrieval should not be selected. **Reasoning:** No target/outcome does not mean zero cost or known failure. **Code:** unified script utility mask. **Trade-off:** honest scope versus fewer choices. **Follow-up:** What is needed to expand? **Pitfall:** Evaluating missing counterfactuals as real quality.

### 58. What is MAE?
**Sample answer:** Mean absolute difference between predicted and actual numeric gain. **Reasoning:** It reports average prediction error magnitude. **Code:** sklearn `mean_absolute_error`. **Trade-off:** simple interpretation but ignores decision threshold utility. **Follow-up:** What decision metric also matters? **Pitfall:** Treating lower MAE as guaranteed better routing.

### 59. Why compare fixed-action baselines?
**Sample answer:** They show whether a learned selection policy beats simple always-STOP/REASON/RETRIEVE strategies. **Reasoning:** A complex router needs a useful reference. **Code:** evaluation scripts. **Trade-off:** simple comparator may omit deployment constraints. **Follow-up:** What about oracle? **Pitfall:** Reporting only the learned result.

### 60. What is a held-out test set for?
**Sample answer:** It estimates performance on data not used to train or tune the final policy. **Reasoning:** Avoid optimistic reuse. **Code:** split files/assertions in training scripts. **Trade-off:** fewer development examples. **Follow-up:** How prevent tuning on test? **Pitfall:** Trying many settings and reporting the best test score.

## Level 7 - Research code and model behavior

### 61. What does LocalLLM do?
**Sample answer:** Loads a Hugging Face tokenizer/model, generates text, and can collect timing, GPU telemetry and token uncertainty metrics. **Reasoning:** It centralizes research inference mechanics. **Code:** `models/llm.py`. **Trade-off:** local control versus large downloads/hardware needs. **Follow-up:** Does app instantiate it? **Pitfall:** Saying lightweight UI always loads Qwen.

### 62. How is device selected?
**Sample answer:** It defaults to CUDA when available, otherwise CPU, unless a device is passed explicitly. **Reasoning:** Supports local hardware selection. **Code:** `LocalLLM.__init__`. **Trade-off:** automatic convenience versus environment variance. **Follow-up:** What dtype? **Pitfall:** Assuming CPU/GPU results and timings are equal.

### 63. What uncertainty metrics are collected?
**Sample answer:** Token entropy, logit margin, selected-token probability/log-probability, and perplexity summaries. **Reasoning:** They summarize output distribution confidence-like signals. **Code:** `_compute_uncertainty_metrics`. **Trade-off:** useful signal versus more output-score memory and interpretation. **Follow-up:** Are they calibrated correctness? **Pitfall:** Calling uncertainty a probability of wrong answer.

### 64. What is KV-cache reuse?
**Sample answer:** Reuse previously computed transformer key/value states for a shared prompt prefix. **Reasoning:** Avoids recomputing prefix during continuation. **Code:** `prefill`, `generate_from_state`. **Trade-off:** lower repeated work versus cache memory/state correctness. **Follow-up:** Why deep-copy? **Pitfall:** Assuming cache is immutable.

### 65. Why synchronize CUDA around timing?
**Sample answer:** GPU work is asynchronous; synchronization makes wall timing include completion. **Reasoning:** Without it, timer may stop after launch. **Code:** `llm.py` CUDA timing blocks. **Trade-off:** accurate measurement versus synchronization overhead. **Follow-up:** What do CUDA events measure? **Pitfall:** Treating event duration as end-to-end latency.

### 66. How does retrieval search passages?
**Sample answer:** It embeds context passages and question with normalized SentenceTransformer vectors, then FAISS inner-product search returns top-k. **Reasoning:** Normalized inner product corresponds to cosine similarity. **Code:** `dense_retriever.py`. **Trade-off:** fast semantic search versus embedding/index quality. **Follow-up:** Is index reusable across tasks? **Pitfall:** Claiming an external knowledge-base index exists.

### 67. Why is HotpotQA retrieval context-specific?
**Sample answer:** `RetrieveAction` reads context from the task metadata and checks dataset name. **Reasoning:** It evaluates evidence selection within provided examples. **Code:** `actions/retrieve.py`. **Trade-off:** controlled context versus no open-world retrieval. **Follow-up:** What if context missing? **Pitfall:** Saying it browses the internet.

### 68. Why are there dataset-specific scorers?
**Sample answer:** Numeric math answers and normalized text answers require different evaluation rules. **Reasoning:** One metric cannot fairly score both tasks. **Code:** `evaluation/gsm8k.py`, `hotpotqa.py`. **Trade-off:** task fidelity versus cross-task score comparability. **Follow-up:** How validate scorer? **Pitfall:** Comparing raw scores as identical measures.

### 69. What does STOP zero out?
**Sample answer:** Additional action workload and telemetry fields, while preserving the already computed BASE answer and quality. **Reasoning:** It models zero incremental work after BASE. **Code:** `actions/stop.py`. **Trade-off:** incremental accounting versus total request accounting. **Follow-up:** How present total cost? **Pitfall:** Reading zeros as zero total inference.

### 70. What can go wrong with joblib model artifacts?
**Sample answer:** Version/schema mismatch, stale features, dependency incompatibility, or loading an untrusted pickle-like artifact. **Reasoning:** Serialization is environment- and trust-sensitive. **Code:** trained `results/router/*.joblib`. **Trade-off:** easy persistence versus portability/security. **Follow-up:** How version artifact? **Pitfall:** Loading unknown joblib files as safe data.

## Level 8 - Debugging and testing

### 71. Chat is disabled. What do you inspect?
**Sample answer:** Adapter status, configured URL, service response and advertised `automatic` mode. **Reasoning:** UI gating reflects capability. **Code:** `chat.py`, adapter status. **Trade-off:** user blocking versus preventing impossible calls. **Follow-up:** How test offline? **Pitfall:** Forcing enablement instead of fixing service readiness.

### 72. Status succeeds but inference times out. Why?
**Sample answer:** Status is a point-in-time check; model loading, queueing, auth, or request path can still fail. **Reasoning:** Health does not guarantee execution. **Code:** status and run calls differ. **Trade-off:** fast readiness probe versus limited assurance. **Follow-up:** How improve diagnostics? **Pitfall:** Removing timeout entirely.

### 73. Upstream returns wrong response type. What happens?
**Sample answer:** Application validates that response is a string and metrics are a mapping; malformed output becomes an upstream failure. **Reasoning:** Enforce boundary contract. **Code:** `service.py`. **Trade-off:** predictable schema versus adapters must normalize variation. **Follow-up:** What test? **Pitfall:** Saving malformed content as success.

### 74. Prompt seems duplicated. How investigate?
**Sample answer:** Trace Streamlit submit state, rerun behavior, request ID, and DB writes; reproduce with a test. **Reasoning:** Duplicate may originate in UI or retry, not inference. **Code:** chat + database flow. **Trade-off:** idempotency adds schema/state. **Follow-up:** What invariant? **Pitfall:** Blaming model sampling.

### 75. App tests pass but remote integration fails. Why?
**Sample answer:** Fake adapters test application behavior, not actual URL, auth, TLS, schema or upstream implementation. **Reasoning:** Unit and contract coverage differ. **Code:** `tests/test_application.py`. **Trade-off:** fast deterministic tests versus integration environment. **Follow-up:** What contract test add? **Pitfall:** Treating unit tests as production readiness.

### 76. Research model fails to load. What do you check?
**Sample answer:** Python/library versions, model identifier/access, disk/cache/network, CUDA/driver and memory. **Reasoning:** Loading spans code, environment and hardware. **Code:** `LocalLLM.__init__`. **Trade-off:** local execution versus resource setup. **Follow-up:** Does app shell require it? **Pitfall:** Debugging Streamlit first when UI doesn't instantiate model.

### 77. GPU latency is lower than wall latency. Is that a bug?
**Sample answer:** Not necessarily; wall time includes CPU/tokenization/waiting and CUDA event time covers device execution. **Reasoning:** Metrics cover different intervals. **Code:** llm timing. **Trade-off:** detail versus user confusion. **Follow-up:** Which should SLA use? **Pitfall:** Comparing values without definitions.

### 78. Why might router validation fail in deployment?
**Sample answer:** Feature order/schema, scaling version, task distribution, or model artifact may differ from training. **Reasoning:** Model depends on exact preprocessing contract. **Code:** saved pipeline and feature config. **Trade-off:** artifact convenience versus versioning. **Follow-up:** How prevent drift? **Pitfall:** Loading only estimator and dropping preprocessing.

### 79. Retrieval scores are high but answers are wrong. Why?
**Sample answer:** Similarity is not proof of evidence sufficiency; generation, multi-hop composition, or answer normalization may fail. **Reasoning:** Retrieval and answer quality are separate stages. **Code:** retriever plus Hotpot scorer. **Trade-off:** top-k coverage versus context noise. **Follow-up:** Measure recall and answer quality separately. **Pitfall:** Treating cosine score as factual confidence.

### 80. What do you do before changing a flaky test?
**Sample answer:** Reproduce, capture environment/data/seed, isolate nondeterminism, then change one cause and add a focused regression check. **Reasoning:** Avoid hiding bugs. **Code:** relevant test and execution trace. **Trade-off:** deterministic fixtures versus realism. **Follow-up:** Is it model randomness or system state? **Pitfall:** Adding sleeps or broad skips immediately.

## Level 9 - Design and product judgment

### 81. Should every AI provider be supported?
**Sample answer:** Not by assertion; add providers based on explicit API contract, capabilities, auth, errors and tests. **Reasoning:** APIs vary in tool use, context, usage and streaming. **Code:** adapter/provider protocols. **Trade-off:** breadth versus reliable behavior. **Follow-up:** Which one first? **Pitfall:** Claiming an OpenAI-compatible shim guarantees compatibility.

### 82. Should inference run in a background job?
**Sample answer:** For long-running production inference, probably; the current local synchronous path is simpler. **Reasoning:** Requests can exceed UI/web timeouts. **Code:** service invocation. **Trade-off:** queue/polling complexity versus responsiveness. **Follow-up:** How persist job state? **Pitfall:** Adding async without cancellation/retry semantics.

### 83. How would you add authentication?
**Sample answer:** Define identity and permissions first, protect API routes, scope DB reads/writes, and store tokens in deployment secret management. **Reasoning:** Auth without tenant isolation is incomplete. **Code:** API currently has no auth middleware. **Trade-off:** security versus setup complexity. **Follow-up:** How prevent IDOR? **Pitfall:** Adding a login screen only.

### 84. Should the UI expose research pages?
**Sample answer:** Keep primary workflow focused but provide discoverable research tools for project users; enforce access separately if needed. **Reasoning:** Navigation is not security. **Code:** collapsed project tools. **Trade-off:** clarity versus discoverability. **Follow-up:** Who needs access? **Pitfall:** Hiding as a substitute for authorization.

### 85. What is a sensible first live integration?
**Sample answer:** One explicit dataset, action, typed contract, fake and real contract tests, telemetry, and held-out comparison to baseline. **Reasoning:** Small end-to-end slice reveals boundary risks. **Code:** application adapter and research actions. **Trade-off:** narrow scope versus broad demo. **Follow-up:** How roll back? **Pitfall:** Integrating every model/provider at once.

### 86. How should cost be represented?
**Sample answer:** Keep units and provenance explicit: measured latency/energy, provider price, or labeled proxy. **Reasoning:** A single unqualified cost hides assumptions. **Code:** action result fields and experiment scripts. **Trade-off:** comparability versus detail. **Follow-up:** Which metric controls a route? **Pitfall:** Treating normalized cost as actual dollars.

### 87. Should the router choose by uncertainty alone?
**Sample answer:** No; uncertainty is one feature and needs validation against action gain and cost. **Reasoning:** Confidence signals can be miscalibrated. **Code:** `LocalLLM` features and training scripts. **Trade-off:** simple rule versus learned context. **Follow-up:** What calibration test? **Pitfall:** Assuming entropy maps directly to correctness.

### 88. How would you monitor a live router?
**Sample answer:** Track action rates, latency, failures, cost, quality sample audits, feature drift, and provider availability with request IDs. **Reasoning:** A policy can degrade silently. **Code:** request IDs and result metrics are groundwork. **Trade-off:** observability cost/privacy. **Follow-up:** How sample labels? **Pitfall:** Logging sensitive prompts indiscriminately.

### 89. How can the UI show real metrics honestly?
**Sample answer:** Display only fields returned with provenance and label missing/estimated values; distinguish incremental from total measurements. **Reasoning:** Avoid implying measurements exist when they do not. **Code:** response metrics and research result fields. **Trade-off:** less polished display versus truthful reporting. **Follow-up:** How represent unavailable? **Pitfall:** Filling missing metrics with zero.

### 90. What makes this interview-ready project credible?
**Sample answer:** Clear scope, traceable source/test evidence, honest limitations, contribution attribution, and a reproducible demonstration. **Reasoning:** Engineering judgment includes stating what is unfinished. **Code:** docs and Git history. **Trade-off:** candid scope versus inflated claims. **Follow-up:** What would you show? **Pitfall:** Memorizing architecture without understanding one code path.

## Level 10 - Ownership, reflection, and follow-ups

### 91. What is your strongest engineering contribution?
**Sample answer:** Turning a research repository into a usable application boundary with UI, API, persistence and testable adapters. **Reasoning:** It addresses the gap between experiment code and interaction. **Code:** application modules. **Trade-off:** foundation versus incomplete end-to-end router. **Follow-up:** What was hardest? **Pitfall:** Claiming research performance as your impact.

### 92. What would you do differently?
**Sample answer:** Agree on the live service contract earlier and make integration status visible as a first-class acceptance criterion. **Reasoning:** Interfaces can exist without a working connection. **Code:** adapter vs router gap. **Trade-off:** earlier coordination versus slower parallel implementation. **Follow-up:** How coordinate? **Pitfall:** Blaming teammate or vague “more testing.”

### 93. How did you preserve research work?
**Sample answer:** Keep application modules separated, preserve research data/scripts/history, and document ownership and limitations. **Reasoning:** Productization should not erase provenance. **Code:** research paths and Git history. **Trade-off:** retaining artifact size versus preserving reproducibility. **Follow-up:** How verify? **Pitfall:** Describing app refactor as authorship of research.

### 94. What does “compatible for any AI” require?
**Sample answer:** A stable normalized contract plus explicit per-provider adapters for capability, auth, errors, streaming, token usage and limits. **Reasoning:** Model APIs are not identical. **Code:** provider boundary is only a start. **Trade-off:** generic interface simplicity versus provider-specific features. **Follow-up:** How handle unsupported features? **Pitfall:** Claiming universal compatibility from protocol typing.

### 95. How do you decide whether to escalate an answer?
**Sample answer:** Estimate each available action's incremental gain and cost, then select the best utility under validated constraints. **Reasoning:** Route based on expected marginal value. **Code:** offline scripts. **Trade-off:** prediction error versus resource use. **Follow-up:** What is fallback? **Pitfall:** Saying current app executes this policy.

### 96. What is the most important limitation?
**Sample answer:** Chat is not connected to a live adaptive routing service. **Reasoning:** Without that, the application cannot deliver the central automated behavior. **Code:** separate application and research paths. **Trade-off:** transparent status versus project ambition. **Follow-up:** What integration contract? **Pitfall:** Burying this under minor UI caveats.

### 97. How do you explain lack of authentication?
**Sample answer:** The current release targets local trusted use; public or shared deployment needs authentication, authorization and data scoping first. **Reasoning:** UI organization is not protection. **Code:** API routes do not enforce user identity. **Trade-off:** simple demo versus safe shared service. **Follow-up:** Minimum viable controls? **Pitfall:** Saying localhost makes every deployment safe.

### 98. How do you know an app answer is real?
**Sample answer:** It comes from a configured upstream response validated and persisted by the service; no default placeholder inference is returned. **Reasoning:** Trace the actual adapter path and run record. **Code:** `execute_prompt`. **Trade-off:** honest disabled state versus always-on demo. **Follow-up:** How audit one run? **Pitfall:** Confusing replayed answer with newly generated one.

### 99. How would you prove the next integration works?
**Sample answer:** Contract tests, one real service smoke test, traceable request IDs, correct persistence, timeout/error checks, and held-out action evaluation. **Reasoning:** Validate software path and model policy separately. **Code:** app tests plus research evaluation. **Trade-off:** test effort versus release confidence. **Follow-up:** What cannot a smoke test prove? **Pitfall:** Equating “HTTP 200” with quality.

### 100. What should the interviewer remember?
**Sample answer:** I can explain the application I built, the research it preserves, and the exact seam still needed for live adaptive inference. **Reasoning:** Accurate ownership and scope show judgment. **Code:** repository structure and contribution note. **Trade-off:** honest framing over exaggerated completeness. **Follow-up:** Ask about one implementation detail. **Pitfall:** Ending without a concrete example.
