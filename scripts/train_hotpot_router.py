
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

DATA = Path("data/traces/hotpotqa_100_299.csv")
OUT = Path("results/router")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

df = pd.read_csv(DATA)

# Only pre-decision information is allowed.
def make_features(frame):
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

    base_columns = [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_avg_power_w",
        "base_energy_j",
        "base_peak_memory_mb",
    ]

    for col in base_columns:
        x[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    return x


X = make_features(df)

y_reason = (
    df["reason_f1"] - df["base_f1"]
).to_numpy()

y_retrieve = (
    df["retrieve_f1"] - df["base_f1"]
).to_numpy()

train_idx, val_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.25,
    random_state=SEED,
    shuffle=True,
)

def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )

reason_model = make_model()
retrieve_model = make_model()

reason_model.fit(X.iloc[train_idx], y_reason[train_idx])
retrieve_model.fit(X.iloc[train_idx], y_retrieve[train_idx])

pred_reason = reason_model.predict(X.iloc[val_idx])
pred_retrieve = retrieve_model.predict(X.iloc[val_idx])

print("TRAIN:", len(train_idx))
print("VALIDATION:", len(val_idx))
print()
print(
    "REASON delta MAE:",
    round(mean_absolute_error(
        y_reason[val_idx], pred_reason
    ), 4)
)
print(
    "RETRIEVE delta MAE:",
    round(mean_absolute_error(
        y_retrieve[val_idx], pred_retrieve
    ), 4)
)

# Use training-set mean incremental action cost.
# Latency includes retrieval work for RETRIEVE.
base_latency = df["base_latency_ms"].to_numpy()
reason_latency = df["reason_latency_ms"].to_numpy()
retrieve_latency = (
    df["retrieve_total_action_latency_ms"].to_numpy()
)

reason_extra = np.maximum(
    0, reason_latency - base_latency
)
retrieve_extra = np.maximum(
    0, retrieve_latency - base_latency
)

# Scale costs to a dimensionless reference.
cost_scale = max(
    float(np.mean(reason_extra[train_idx])),
    float(np.mean(retrieve_extra[train_idx])),
    1.0,
)

reason_cost = float(
    np.mean(reason_extra[train_idx]) / cost_scale
)
retrieve_cost = float(
    np.mean(retrieve_extra[train_idx]) / cost_scale
)

print()
print("Normalized REASON cost:", round(reason_cost, 4))
print("Normalized RETRIEVE cost:", round(retrieve_cost, 4))

def evaluate(lam):
    # STOP utility = 0
    utility = np.column_stack([
        np.zeros(len(val_idx)),
        pred_reason - lam * reason_cost,
        pred_retrieve - lam * retrieve_cost,
    ])

    chosen = utility.argmax(axis=1)

    f1 = np.column_stack([
        df["base_f1"].to_numpy()[val_idx],
        df["reason_f1"].to_numpy()[val_idx],
        df["retrieve_f1"].to_numpy()[val_idx],
    ])

    latency = np.column_stack([
        base_latency[val_idx],
        reason_latency[val_idx],
        retrieve_latency[val_idx],
    ])

    selected = np.arange(len(val_idx))

    return {
        "lambda": float(lam),
        "mean_f1": float(np.mean(f1[selected, chosen])),
        "mean_latency_ms": float(
            np.mean(latency[selected, chosen])
        ),
        "stop_count": int(np.sum(chosen == 0)),
        "reason_count": int(np.sum(chosen == 1)),
        "retrieve_count": int(np.sum(chosen == 2)),
    }

# Report a small, predefined range of tradeoffs.
lambdas = [0.0, 0.02, 0.05, 0.10, 0.20]
results = [evaluate(lam) for lam in lambdas]

print("\nCONTROLLER VALIDATION RESULTS")
print(pd.DataFrame(results).to_string(index=False))

# Fixed-action baselines and retrospective oracle.
f1_val = np.column_stack([
    df["base_f1"].to_numpy()[val_idx],
    df["reason_f1"].to_numpy()[val_idx],
    df["retrieve_f1"].to_numpy()[val_idx],
])

print("\nBASELINES")
print("Always STOP:", round(f1_val[:, 0].mean(), 4))
print("Always REASON:", round(f1_val[:, 1].mean(), 4))
print("Always RETRIEVE:", round(f1_val[:, 2].mean(), 4))
print("Quality oracle:", round(f1_val.max(axis=1).mean(), 4))

pd.DataFrame(results).to_csv(
    OUT / "validation_tradeoffs.csv",
    index=False,
)

with open(OUT / "experiment_config.json", "w") as f:
    json.dump({
        "seed": SEED,
        "train_tasks": len(train_idx),
        "validation_tasks": len(val_idx),
        "ridge_alpha": 10.0,
        "lambdas": lambdas,
        "cost_scale_ms": cost_scale,
        "reason_cost": reason_cost,
        "retrieve_cost": retrieve_cost,
        "feature_columns": list(X.columns),
        "data_source": str(DATA),
        "original_100_test_untouched": True,
    }, f, indent=2)
