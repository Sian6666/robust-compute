# 4. Research Explained

## The central question

For a task, can a system decide whether extra inference is worth its cost? The research frames this as action selection under an objective such as:

`utility(action) = predicted_quality_gain(action) - lambda * normalized_incremental_cost(action)`

`lambda` controls how strongly cost matters. A low value favors answer quality; a high value favors cheaper/faster actions. The exact quality score and cost units vary by experiment. This is an experiment objective, not an app-wide production billing equation.

## A task and a decision

`Task` has `task_id`, `dataset`, `question`, `ground_truth`, and optional `metadata`. A BASE inference creates an initial answer and telemetry. A state builder extracts what is available at decision time. It must not include the correct answer, actual quality of an unchosen action, or other counterfactual information; using those would leak the label into the predictor.

The research action families include:

- **STOP:** use the already generated BASE answer. It has zero *additional* inference work; the BASE computation has already happened.
- **REASON:** spend more generation tokens on a longer reasoning prompt.
- **RETRIEVE:** on HotpotQA, find relevant paragraphs from the task's supplied context and generate with those passages.

These are research experiments. They are not selectable from the production chat UI today.

## Datasets and scopes

- **GSM8K:** grade-school math word problems; the scorer extracts/normalizes a final numeric answer. BASE and REASON implementations explicitly check for `gsm8k`.
- **HotpotQA:** multi-hop question answering; scoring normalizes textual answers. The retrieval action uses context supplied in `Task.metadata` and current code fixes `top_k=2` by default.
- **Combined router experiment:** the training script combines GSM8K and HotpotQA examples, predicts task family, and estimates action gains. Its source comments and assertions show a specific split, not a universal sample claim.

## State features

`StateBuilder` combines an all-MiniLM-L6-v2 normalized question embedding with structured features: question length/counts and selected lexical indicators, BASE token counts and truncation signal, answer length/numeric signal, and measured runtime/GPU telemetry. Features reflect observable state at routing time. Embeddings and feature extraction require model dependencies and add compute of their own.

## Training and validation

One GSM8K demo trains a Ridge regressor on `reason_quality - base_quality`, predicts gain, and compares the prediction to a fixed normalized cost threshold. HotpotQA training estimates `reason_f1 - base_f1` and `retrieve_f1 - base_f1`, then evaluates action choices over predefined lambda values. The unified script also classifies the task type and uses cross-validated task probabilities while fitting gain predictors. Its retrieve action is masked for predicted GSM8K because that outcome was not collected there.

Important evaluation questions:

1. Is the split by task and fixed with a seed?
2. Did any feature include ground-truth/counterfactual data?
3. Are gains measured on held-out examples?
4. Are cost scales measured or merely proxies?
5. Are all actions evaluable for all task families?
6. Does the script compare against always-action baselines and an oracle? An oracle is an upper bound using outcomes known after the fact, not a deployable policy.
7. Are small sample sizes and model/dataset specificity disclosed?

## What “uncertainty” means here

When enabled, `LocalLLM` collects generation token scores and summarizes entropy, top-two logit margin, selected-token probability/log probability, and perplexity. These are model-output signals. They are not calibrated probabilities that the final answer is correct. A confident incorrect answer is possible; a low margin alone does not prove an escalation is useful.

## KV-cache and measurement work

`LocalLLM.prefill` performs prompt prefill and retains past key/value state. `generate_from_state` deep-copies the cache because generation mutates it, tokenizes only the continuation, constructs the full attention mask, and generates from the saved prefix. This can avoid recomputing a shared prefix in a controlled experiment. It has memory, model-compatibility, and correctness constraints and is not connected to normal Chat requests.

The research measures wall time, CUDA event time, peak memory, and sampled GPU power/utilization where available. CPU and GPU timings are not interchangeable; asynchronous CUDA work requires synchronization around measurements. Energy may be estimated from sampled power and time. Cite the exact trace/result and protocol before quoting a number.

## Interpretation guardrails

- Results are tied to models, prompts, datasets, split design, hardware, and cost assumptions.
- RETRIEVE only applies when context exists; code does not fetch web evidence.
- A quality oracle is retrospective and uses observed outcomes.
- Offline replay selects/actions over stored records; it does not validate a live service.
- `routing/router.py` and `baselines.py` are empty at the audited head.
- No general online routing entry point exists to bridge an arbitrary app prompt into the research pipeline.
