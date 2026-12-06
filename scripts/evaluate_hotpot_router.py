
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = Path("data/traces/hotpotqa_100_299.csv")
TEST_PATH = Path("data/traces/hotpotqa_100.csv")
OUT = Path("results/router")
OUT.mkdir(parents=True, exist_ok=True)


LAMBDA = 0.05

train = pd.read_csv(TRAIN_PATH)
original = pd.read_csv(TEST_PATH)

split = pd.read_csv(
    "data/splits/hotpotqa_100_split.csv"
)

test_ids = set(
    split.loc[
        split["split"] == "test",
        "task_id"
    ]
)

test = original[
    original["task_id"].isin(test_ids)
].copy()

assert len(test) == 20, (
    f"Expected 20 test tasks, got {len(test)}"
)

assert test["task_id"].is_unique
assert not (
    set(train["task_id"]) & set(test["task_id"])
), "Train/test task overlap detected"

print("Original held-out split verified.")
print("Training tasks:", len(train))
print("Test tasks:", len(test))

def features(frame):
    q = frame["question"].fillna("").astype(str)
    words = q.str.split()

    x = pd.DataFrame(index=frame.index)

    x["question_chars"] = q.str.len()
    x["question_words"] = words.str.len()
    x["question_question_marks"] = q.str.count(r"\?")
    x["question_commas"] = q.str.count(",")
    x["question_and"] = q.str.count(r"\band\b")
    x["question_or"] = q.str.count(r"\bor\b")

    for word in [
        "who", "what", "when", "where",
        "which", "why", "how"
    ]:
        x[f"starts_{word}"] = (
            q.str.lower().str.startswith(word + " ")
        ).astype(int)

    for col in [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_avg_power_w",
        "base_energy_j",
        "base_peak_memory_mb",
    ]:
        x[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    return x

X_train = features(train)
X_test = features(test)

def model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )

reason_model = model()
retrieve_model = model()

reason_model.fit(
    X_train,
    train["reason_f1"] - train["base_f1"]
)
retrieve_model.fit(
    X_train,
    train["retrieve_f1"] - train["base_f1"]
)

pred_reason = reason_model.predict(X_test)
pred_retrieve = retrieve_model.predict(X_test)

base_train_latency = train["base_latency_ms"].to_numpy()

reason_extra = np.maximum(
    0,
    train["reason_latency_ms"].to_numpy()
    - base_train_latency,
)
retrieve_extra = np.maximum(
    0,
    train["retrieve_total_action_latency_ms"].to_numpy()
    - base_train_latency,
)

scale = max(
    reason_extra.mean(),
    retrieve_extra.mean(),
    1.0,
)

reason_cost = reason_extra.mean() / scale
retrieve_cost = retrieve_extra.mean() / scale

utility = np.column_stack([
    np.zeros(len(test)),
    pred_reason - LAMBDA * reason_cost,
    pred_retrieve - LAMBDA * retrieve_cost,
])

chosen = utility.argmax(axis=1)

quality = test[
    ["base_f1", "reason_f1", "retrieve_f1"]
].to_numpy()

latency = test[
    [
        "base_latency_ms",
        "reason_latency_ms",
        "retrieve_total_action_latency_ms",
    ]
].to_numpy()

energy = test[
    ["base_energy_j", "reason_energy_j", "retrieve_energy_j"]
].to_numpy()

rows = np.arange(len(test))

names = ["STOP", "REASON", "RETRIEVE"]

results = []

for i, name in enumerate(names):
    results.append({
        "policy": f"Always {name}",
        "mean_f1": float(quality[:, i].mean()),
        "mean_latency_ms": float(latency[:, i].mean()),
        "mean_gpu_energy_j": float(energy[:, i].mean()),
    })

results.append({
    "policy": "Learned router",
    "mean_f1": float(quality[rows, chosen].mean()),
    "mean_latency_ms": float(latency[rows, chosen].mean()),
    "mean_gpu_energy_j": float(energy[rows, chosen].mean()),
})

oracle_choice = quality.argmax(axis=1)

results.append({
    "policy": "Quality oracle (retrospective)",
    "mean_f1": float(quality[rows, oracle_choice].mean()),
    "mean_latency_ms": float(
        latency[rows, oracle_choice].mean()
    ),
    "mean_gpu_energy_j": float(
        energy[rows, oracle_choice].mean()
    ),
})

results_df = pd.DataFrame(results)

print("\nFINAL HELD-OUT TEST RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nROUTER ACTION COUNTS")
for i, name in enumerate(names):
    print(name, int((chosen == i).sum()))

results_df.to_csv(
    OUT / "final_test_results.csv",
    index=False,
)

details = test[
    ["task_id", "question", "ground_truth"]
].copy()

details["chosen_action"] = [
    names[i] for i in chosen
]
details["pred_delta_reason"] = pred_reason
details["pred_delta_retrieve"] = pred_retrieve
details["selected_f1"] = quality[rows, chosen]

details.to_csv(
    OUT / "final_test_decisions.csv",
    index=False,
)

print("\nSaved final test results and decisions.")
