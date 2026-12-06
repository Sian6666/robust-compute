from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("data/traces")
RESULTS = Path("results/router")
ACTIONS = ("STOP", "REASON", "RETRIEVE")


def numeric(frame, name):
    if name in frame:
        return pd.to_numeric(frame[name], errors="coerce")
    return pd.Series(np.nan, index=frame.index)


def hotpot_features(frame):
    q = frame["question"].fillna("").astype(str)
    x = pd.DataFrame(index=frame.index)
    x["question_chars"] = q.str.len()
    x["question_words"] = q.str.split().str.len()
    x["question_question_marks"] = q.str.count(r"\?")
    x["question_commas"] = q.str.count(",")
    x["question_and"] = q.str.count(r"\band\b")
    x["question_or"] = q.str.count(r"\bor\b")
    for word in ("who", "what", "when", "where", "which", "why", "how"):
        x[f"starts_{word}"] = q.str.lower().str.startswith(word + " ").astype(int)
    for col in ("base_input_tokens", "base_output_tokens", "base_latency_ms", "base_avg_power_w", "base_energy_j", "base_peak_memory_mb"):
        x[col] = numeric(frame, col)
    return x


def gsm_features(frame):
    q = frame["question"].fillna("").astype(str)
    x = pd.DataFrame(index=frame.index)
    x["question_chars"] = q.str.len()
    x["question_words"] = q.str.split().str.len()
    x["question_numbers"] = q.str.count(r"\d+")
    x["question_operations"] = q.str.count(r"\b(?:more|less|twice|half|total|each|per)\b")
    for col in (
        "base_input_tokens", "base_output_tokens", "base_latency_ms", "base_avg_power_w",
        "base_energy_j", "base_peak_memory_mb", "base_mean_token_entropy",
        "base_max_token_entropy", "base_min_selected_token_probability",
        "base_mean_log_probability", "base_perplexity",
    ):
        x[col] = numeric(frame, col)
    return x


def unified_features(frame, numeric_features):
    """Exact preprocessing used in scripts/train_unified_router.py."""
    q = frame["question"].fillna("").astype(str)
    a = frame["base_answer"].fillna("").astype(str)
    x = pd.DataFrame(index=frame.index)
    x["combined_text"] = "QUESTION: " + q + " BASE ANSWER: " + a
    x["question_chars"] = q.str.len()
    x["question_words"] = q.str.split().str.len()
    x["question_numbers"] = q.str.count(r"\d+")
    x["answer_chars"] = a.str.len()
    x["answer_words"] = a.str.split().str.len()
    for col in (
        "base_input_tokens", "base_output_tokens", "base_latency_ms", "base_avg_power_w",
        "base_energy_j", "base_peak_memory_mb", "base_avg_gpu_utilization",
    ):
        x[col] = numeric(frame, col)
    missing = set(numeric_features) - set(x.columns)
    if missing:
        raise ValueError(f"Unified feature schema mismatch: {sorted(missing)}")
    return x


@st.cache_resource
def load_models():
    gsm = joblib.load(RESULTS / "gsm8k_router.joblib")
    unified = joblib.load(RESULTS / "unified_router.joblib")
    train = pd.read_csv(ROOT / "hotpotqa_100_299.csv")

    def model():
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))

    reason, retrieve = model(), model()
    features = hotpot_features(train)
    reason.fit(features, train["reason_f1"] - train["base_f1"])
    retrieve.fit(features, train["retrieve_f1"] - train["base_f1"])
    reason_extra = np.maximum(0, numeric(train, "reason_latency_ms") - numeric(train, "base_latency_ms"))
    retrieve_extra = np.maximum(0, numeric(train, "retrieve_total_action_latency_ms") - numeric(train, "base_latency_ms"))
    scale = max(float(reason_extra.mean()), float(retrieve_extra.mean()), 1.0)
    costs = {"STOP": 0.0, "REASON": float(reason_extra.mean() / scale), "RETRIEVE": float(retrieve_extra.mean() / scale)}
    return gsm, reason, retrieve, costs, unified


@st.cache_data
def load_data():
    gsm = pd.read_csv(ROOT / "gsm8k_500_uncertainty.csv")
    hotpot = pd.read_csv(ROOT / "hotpotqa_100.csv")
    split = pd.read_csv("data/splits/hotpotqa_100_split.csv")
    if "split" in hotpot.columns:
        hotpot = hotpot.drop(columns="split")
    hotpot = hotpot.merge(split[["task_id", "split"]], on="task_id", validate="one_to_one")
    gsm = gsm[gsm["split"] == "test"].copy()
    hotpot = hotpot[hotpot["split"] == "test"].copy()
    gsm["source_family"] = "GSM8K"
    hotpot["source_family"] = "HotpotQA"
    return gsm.reset_index(drop=True), hotpot.reset_index(drop=True)


def predict_specialized(frame, family, lam, gsm_model, reason_model, retrieve_model, costs):
    if family == "GSM8K":
        dr = float(gsm_model.predict(gsm_features(frame))[0])
        return {"family": family, "prob_hotpot": None, "gains": {"REASON": dr},
                "utilities": {"STOP": 0.0, "REASON": dr - lam},
                "costs": {"STOP": 0.0, "REASON": 1.0}}
    x = hotpot_features(frame)
    dr = float(reason_model.predict(x)[0])
    dt = float(retrieve_model.predict(x)[0])
    return {"family": family, "prob_hotpot": None,
            "gains": {"REASON": dr, "RETRIEVE": dt},
            "utilities": {"STOP": 0.0, "REASON": dr - lam * costs["REASON"],
                          "RETRIEVE": dt - lam * costs["RETRIEVE"]}, "costs": costs}


def predict_unified(frame, lam, bundle):
    x = unified_features(frame, bundle["numeric_features"])
    p = float(bundle["classifier"].predict_proba(x)[0, 1])
    family = "HotpotQA" if p >= 0.5 else "GSM8K"
    gain_x = x[bundle["numeric_features"]].copy()
    gain_x["prob_hotpot"] = p
    gain_x["prob_gsm"] = 1 - p
    dr = float(bundle["reason_model"].predict(gain_x)[0])
    dt = float(bundle["retrieve_model"].predict(gain_x)[0])
    costs = {"STOP": 0.0, "REASON": float(bundle["reason_cost"]),
             "RETRIEVE": float(bundle["retrieve_cost"])}
    utilities = {"STOP": 0.0, "REASON": dr - lam * costs["REASON"]}
    if family == "HotpotQA":
        utilities["RETRIEVE"] = dt - lam * costs["RETRIEVE"]
    return {"family": family, "prob_hotpot": p,
            "gains": {"REASON": dr, "RETRIEVE": dt}, "utilities": utilities, "costs": costs}


def measured_outcome(record, family, action):
    """Recorded trace; Hotpot escalations are estimated cumulative BASE + action."""
    if family == "GSM8K":
        if action == "RETRIEVE":
            return None
        prefix = "base" if action == "STOP" else "reason"
        path = "stop" if action == "STOP" else "reason"
        return {
            "answer": record[f"{prefix}_answer"],
            "quality": float(record[f"{prefix}_quality"]),
            "latency": float(record[f"{path}_path_total_latency_ms"]),
            "energy": float(record[f"{path}_path_total_energy_j"]),
            "cost_type": "Recorded cumulative path",
        }
    prefix = {"STOP": "base", "REASON": "reason", "RETRIEVE": "retrieve"}[action]
    action_latency = "retrieve_total_action_latency_ms" if action == "RETRIEVE" else f"{prefix}_latency_ms"
    latency = float(record[action_latency])
    energy = float(record[f"{prefix}_energy_j"])
    cost_type = "Recorded BASE action"
    if action != "STOP":
        latency += float(record["base_latency_ms"])
        energy += float(record["base_energy_j"])
        cost_type = "Estimated cumulative BASE + action (GPU energy excludes some CPU work)"
    return {"answer": record[f"{prefix}_answer"], "quality": float(record[f"{prefix}_f1"]),
            "latency": latency, "energy": energy, "cost_type": cost_type}


def display_outcome(action, outcome, selected):
    with st.container(border=True):
        st.markdown(f"**{action}** {'— Selected by controller' if selected else ''}")
        st.write(str(outcome["answer"]))
        a, b, c = st.columns(3)
        a.metric("Recorded quality", f"{outcome['quality']:.3f}")
        b.metric("Path latency", f"{outcome['latency']:.0f} ms")
        c.metric("Path GPU energy", f"{outcome['energy']:.2f} J")
        st.caption(outcome["cost_type"])


def evaluate_on_test(data, mode, lam, models):
    gsm_model, reason_model, retrieve_model, costs, bundle = models
    records = []
    for family, frame in data:
        for i in range(len(frame)):
            row = frame.iloc[[i]]
            pred = (predict_unified(row, lam, bundle) if mode == "Unified (automatic)" else
                    predict_specialized(row, family, lam, gsm_model, reason_model, retrieve_model, costs))
            action = max(pred["utilities"], key=pred["utilities"].get)
            outcome = measured_outcome(row.iloc[0], family, action)
            records.append({"Family": family, "Action": action,
                            "Quality": np.nan if outcome is None else outcome["quality"],
                            "Latency (ms)": np.nan if outcome is None else outcome["latency"],
                            "GPU energy (J)": np.nan if outcome is None else outcome["energy"],
                            "Predicted family": pred["family"]})
    return pd.DataFrame(records)


try:
    models = load_models()
    gsm_test, hotpot_test = load_data()
except Exception as exc:
    st.error(f"Could not load router artifacts or traces: {exc}")
    st.info("Run scripts/train_unified_router.py and scripts/train_gsm8k_router_demo.py first, from the project root.")
    st.stop()

gsm_model, hotpot_reason, hotpot_retrieve, hotpot_costs, unified_bundle = models

st.title("🧠 RobustCompute")
st.caption("Adaptive inference routing · Research prototype · Offline held-out trace replay")
overview, simulator, performance, findings = st.tabs(["Overview", "Router Simulator", "Performance", "Research Findings"])

with overview:
    st.subheader("Research objective")
    st.write("Predict which inference intervention will improve an answer enough to justify its cost. The unified prototype infers the task family from the question, BASE answer and telemetry; the specialized baseline uses a manually provided task family.")
    st.latex(r"a^* = \arg\max_{a \in \mathcal A(x)} [\widehat{\Delta Q}(a\mid x)-\lambda C(a)]")
    a, b, c = st.columns(3)
    a.metric("GSM8K traces", "500")
    b.metric("HotpotQA traces", "300")
    c.metric("Held-out questions", "95")
    st.code("Question → BASE answer + telemetry → shared features → task classifier\n"
            "       → action-gain models → cost-aware selector → STOP / REASON / RETRIEVE", language="text")
    st.info("The unified controller has one shared REASON predictor and a HotpotQA-only RETRIEVE predictor. RETRIEVE is masked for questions classified as GSM8K because retrieval outcomes were not collected for GSM8K.")

with simulator:
    st.subheader("Held-out question replay")
    mode = st.radio("Controller", ["Unified (automatic)", "Specialized (baseline)"], horizontal=True)
    lam = st.slider("Cost sensitivity (λ)", 0.0, 1.0, 0.05, 0.01,
                    help="Adjusts the decision for the selected question. It does not retrain the models.")
    # This selector chooses a recorded trace to replay, not the unified controller's task label.
    source = st.selectbox("Question collection (for selecting a recorded example)",
                          ["Both collections", "GSM8K", "HotpotQA"])
    options = []
    if source in ("Both collections", "GSM8K"):
        options.extend(("GSM8K", i) for i in range(len(gsm_test)))
    if source in ("Both collections", "HotpotQA"):
        options.extend(("HotpotQA", i) for i in range(len(hotpot_test)))
    selected = st.selectbox("Held-out question", range(len(options)),
                            format_func=lambda j: (
                                f"{options[j][0]} · Task "
                                f"{(gsm_test if options[j][0] == 'GSM8K' else hotpot_test).iloc[options[j][1]]['task_id']}: "
                                f"{str((gsm_test if options[j][0] == 'GSM8K' else hotpot_test).iloc[options[j][1]]['question'])[:85]}"
                            ))
    family, idx = options[selected]
    row = (gsm_test if family == "GSM8K" else hotpot_test).iloc[[idx]]
    record = row.iloc[0]
    st.markdown("### Input and BASE result")
    st.write(record["question"])
    st.markdown("**BASE answer**")
    st.write(str(record["base_answer"]))
    with st.expander("BASE telemetry available to controller"):
        fields = ["base_input_tokens", "base_output_tokens", "base_latency_ms",
                  "base_avg_power_w", "base_energy_j", "base_peak_memory_mb",
                  "base_avg_gpu_utilization"]
        st.dataframe(pd.DataFrame({"Feature": fields, "Value": [record.get(k, np.nan) for k in fields]}),
                     hide_index=True, use_container_width=True)

    key = (mode, family, str(record["task_id"]), round(lam, 4))
    if st.button("Run adaptive controller", type="primary"):
        st.session_state["last_run_key"] = key
    if st.session_state.get("last_run_key") != key:
        st.info("Click Run adaptive controller to reveal the model's decision and recorded outcomes.")
    else:
        prediction = (predict_unified(row, lam, unified_bundle) if mode == "Unified (automatic)" else
                      predict_specialized(row, family, lam, gsm_model, hotpot_reason, hotpot_retrieve, hotpot_costs))
        utilities = prediction["utilities"]
        choice = max(utilities, key=utilities.get)
        st.markdown("### Model decision")
        if mode == "Unified (automatic)":
            p = prediction["prob_hotpot"]
            c1, c2 = st.columns(2)
            c1.metric("Predicted GSM8K probability", f"{1-p:.1%}")
            c2.metric("Predicted HotpotQA probability", f"{p:.1%}")
            st.write(f"**Automatically inferred task family:** {prediction['family']}")
            st.caption("The question collection selector above is NOT passed as a task label to the unified controller.")
        else:
            st.write(f"**Provided task family (baseline):** {family}")
        st.success(f"Selected action: **{choice}**")
        st.metric("Selected utility", f"{utilities[choice]:+.4f}")
        decision_table = pd.DataFrame([
            {"Action": action, "Predicted gain": 0.0 if action == "STOP" else prediction["gains"][action],
             "Normalized cost proxy": prediction["costs"][action], "Utility": utility}
            for action, utility in utilities.items()
        ])
        st.dataframe(decision_table, hide_index=True, use_container_width=True)
        st.bar_chart(decision_table.set_index("Action")["Utility"])
        st.caption("Cost coefficients are normalized proxies, not calibrated per-question cost forecasts. REASON gain is shared across task families in unified mode.")
        if prediction["family"] != family:
            st.warning("The inferred task family differs from this trace's source. Only actions with recorded outcomes for the source can be evaluated.")
        st.markdown("### Recorded outcomes")
        st.write(f"**Ground truth:** {record['ground_truth']}")
        for action in ("STOP", "REASON", "RETRIEVE"):
            outcome = measured_outcome(record, family, action)
            if outcome is not None:
                display_outcome(action, outcome, action == choice)
        chosen_outcome = measured_outcome(record, family, choice)
        if chosen_outcome is None:
            st.warning("No recorded outcome for the chosen action on this task. Quality cannot be evaluated.")
        else:
            st.metric("Selected action's recorded quality", f"{chosen_outcome['quality']:.3f}")
        st.caption("Offline replay: the controller predicts a decision; the displayed answer and measurements come from stored traces, not new LLM inference.")

with performance:
    st.subheader("Performance and cost sensitivity")
    st.caption("The frozen benchmark below uses λ=0.05. The interactive replay evaluation below recomputes choices at your chosen λ without retraining.")
    st.markdown("### Frozen specialized-controller benchmarks")
    hotpot_results = pd.read_csv(RESULTS / "final_test_results.csv")
    st.markdown("**HotpotQA · 20 held-out questions · token F1**")
    st.dataframe(hotpot_results, hide_index=True, use_container_width=True)
    if {"policy", "mean_f1"}.issubset(hotpot_results.columns):
        st.bar_chart(hotpot_results.set_index("policy")["mean_f1"])
    gsm_results = pd.DataFrame([
        {"Policy": "Always STOP", "Accuracy": 0.2667},
        {"Policy": "Always REASON", "Accuracy": 0.7600},
        {"Policy": "Specialized router (λ=0.05)", "Accuracy": 0.7600},
        {"Policy": "Unified router (λ=0.05)", "Accuracy": 0.7600},
    ])
    st.markdown("**GSM8K · 75 held-out questions · exact-answer accuracy**")
    st.dataframe(gsm_results, hide_index=True, use_container_width=True)
    st.bar_chart(gsm_results.set_index("Policy")["Accuracy"])
    st.markdown("### Dynamic held-out replay evaluation")
    eval_mode = st.radio("Evaluate controller", ["Unified (automatic)", "Specialized (baseline)"], horizontal=True, key="eval_mode")
    eval_lam = st.slider("Evaluation cost sensitivity (λ)", 0.0, 1.0, 0.05, 0.01, key="eval_lambda")
    if st.button("Recompute held-out decisions"):
        result = evaluate_on_test((("GSM8K", gsm_test), ("HotpotQA", hotpot_test)), eval_mode, eval_lam, models)
        st.session_state["evaluation"] = (eval_mode, eval_lam, result)
    saved = st.session_state.get("evaluation")
    if saved is not None and saved[0] == eval_mode and saved[1] == eval_lam:
        summary = saved[2].groupby("Family", as_index=False).agg(
            Questions=("Action", "size"), Mean_quality=("Quality", "mean"),
            Mean_path_latency_ms=("Latency (ms)", "mean"), Mean_path_gpu_energy_j=("GPU energy (J)", "mean"),
        )
        st.dataframe(summary, hide_index=True, use_container_width=True)
        st.markdown("**Action counts**")
        st.dataframe(pd.crosstab(saved[2]["Family"], saved[2]["Action"]), use_container_width=True)
        st.caption("GSM8K quality = accuracy; HotpotQA quality = F1. Do not average them into a single score. HotpotQA escalated path costs are estimated as BASE + recorded action; GSM8K path costs are recorded cumulatively.")
    else:
        st.info("Click Recompute held-out decisions to evaluate the selected controller and λ.")

with findings:
    st.subheader("Research findings and limitations")
    st.markdown("""
**Observed:** GSM8K REASON achieved 76.0% accuracy on 75 held-out questions; HotpotQA RETRIEVE achieved 0.6148 F1 on 20 held-out questions. The unified router classified all 95 held-out questions into their source task families and selected REASON for all GSM8K questions and RETRIEVE for all HotpotQA questions at λ=0.05.

**What this does not establish:** Fine-grained adaptive routing. The learned controller currently behaves much like a task-family policy. Perfect two-family classification is not evidence of generalization to novel question types.

**Limitations:**
- Shared REASON gain prediction MAE was 0.4854 on the combined held-out set.
- GSM8K accuracy and HotpotQA token F1 are different targets.
- RETRIEVE has no GSM8K outcome labels, so it is masked for predicted GSM8K tasks.
- The unified model uses task probabilities and numeric telemetry for gain prediction; question/answer text directly informs the classifier, not the gain regressor.
- Action-cost coefficients are proxies rather than calibrated per-task estimates.
- HotpotQA cumulative path costs are estimated from separate trace measurements.
- The interface replays held-out traces rather than executing live inference.
- The HotpotQA test set contains only 20 questions.

**Next research steps:** Gather retrieval outcomes across task types; use semantic text embeddings in the shared gain predictor; estimate incremental cost per task; calibrate and test on unseen task families; run online end-to-end evaluations.
""")

st.divider()
st.caption("RobustCompute · Experimental prototype · Preliminary, non-production results")
