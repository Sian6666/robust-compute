# 12. Glossary

| Term | Beginner definition |
|---|---|
| Adapter | A small object that translates an application's expected operations into a particular service/API. |
| Action | One possible inference path, such as stop, reason longer, or retrieve evidence. |
| BASE | The initial, relatively short inference attempt used as a reference point. |
| Capability | A mode or operation a service says it can perform. |
| CUDA event time | GPU elapsed time measured with GPU events; it may differ from end-to-end wall time. |
| Counterfactual | An outcome for an action that was not selected in a live decision; research can observe it only by running that action offline. |
| Cost proxy | An approximate cost measure used for comparison when direct price/resource cost is unavailable. |
| Dense retrieval | Finding text passages with nearby vector embeddings. |
| Embedding | A vector representation of text intended to capture semantic similarity. |
| Energy | Work over time; in these experiments it may be calculated from sampled power and duration. |
| FAISS | A library for efficient similarity search over vectors. |
| FastAPI | Python framework for HTTP APIs with typed schemas and OpenAPI docs. |
| Feature leakage | Accidentally giving a model information at training time that would not be known when making a real decision. |
| Ground truth | The dataset's expected correct answer used for scoring. It must not enter pre-decision router features. |
| Held-out test set | Examples reserved to evaluate a model after choices are finalized. |
| HotpotQA | A question-answer dataset designed for multi-hop reasoning and supporting evidence. |
| HTTP status code | Number describing an HTTP result, such as 200 success, 422 invalid request, 503 unavailable, 504 timeout. |
| Inference | Using a trained model to produce an output. |
| KV cache | Stored transformer key/value tensors that let generation reuse previously processed tokens. |
| Latency | Time for an operation to finish; specify whether it is wall time, model time, or an incremental action. |
| Logistic regression | A classification model that estimates class probabilities from input features. |
| MAE | Mean absolute error; average absolute difference between predicted and actual values. |
| Normalization | Transforming values into a common representation, such as answer text or vector length. |
| Oracle | Retrospective choice of the best action after seeing true outcomes; useful as an upper bound, not deployable routing. |
| OpenAI-compatible API | An API that follows a particular request/response convention; it does not mean every provider behaves identically. |
| Provider | A model-serving service/vendor that accepts requests and returns model outputs. |
| Ridge regression | Linear regression with an L2 penalty that discourages very large model coefficients. |
| Router | Logic/model that selects an action or provider for a request. |
| SQLite | Embedded relational database stored in a local file. |
| State | Information available to a policy when it must make a decision. |
| Streamlit | Python framework for quickly building interactive web apps. |
| Telemetry | Measurements about runtime and hardware, such as elapsed time, power, memory, or utilization. |
| Train/validation/test | Fit model / choose settings / estimate final generalization on separate data splits. |
| Utility | A score that combines expected benefit and a penalty for cost. |
| Wall time | Time measured by a normal clock around the full operation, including waiting for async GPU work to finish. |
| Warmup | Initial runs used to reduce one-time startup effects before measuring performance. |
