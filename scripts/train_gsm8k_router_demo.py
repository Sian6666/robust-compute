
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

SOURCE = Path("data/traces/gsm8k_500_uncertainty.csv")
OUT = Path("results/router")
OUT.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.05
ALPHA = 10.0

df = pd.read_csv(SOURCE)

assert len(df) == 500
assert df["task_id"].is_unique
assert set(df["split"].unique()) == {"train", "validation", "test"}

def features(frame):
    q = frame["question"].fillna("").astype(str)
    x = pd.DataFrame(index=frame.index)

    x["question_chars"] = q.str.len()
    x["question_words"] = q.str.split().str.len()
    x["question_numbers"] = q.str.count(r"\d+")
    x["question_operations"] = q.str.count(
        r"\b(?:more|less|twice|half|total|each|per)\b"
    )

    columns = [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_avg_power_w",
        "base_energy_j",
        "base_peak_memory_mb",
        "base_mean_token_entropy",
        "base_max_token_entropy",
        "base_min_selected_token_probability",
        "base_mean_log_probability",
        "base_perplexity",
    ]

    for col in columns:
        x[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    return x

train = df[df["split"] == "train"].copy()
val = df[df["split"] == "validation"].copy()
test = df[df["split"] == "test"].copy()

X_train = features(train)
X_val = features(val)

y_train = train["reason_quality"] - train["base_quality"]
y_val = val["reason_quality"] - val["base_quality"]

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=ALPHA),
)

model.fit(X_train, y_train)

pred = model.predict(X_val)

print("Train:", len(train))
print("Validation:", len(val))
print("Test reserved:", len(test))
print(
    "Validation delta MAE:",
    round(mean_absolute_error(y_val, pred), 4)
)

# Incremental latency of the REASON path.
extra = np.maximum(
    0,
    train["reason_path_total_latency_ms"].to_numpy()
    - train["stop_path_total_latency_ms"].to_numpy()
)

cost_reference = max(float(extra.mean()), 1.0)

def evaluate(frame, predictions):
    # REASON cost normalized by the training mean.
    # STOP utility is zero.
    choose_reason = predictions > LAMBDA

    quality = np.where(
        choose_reason,
        frame["reason_quality"].to_numpy(),
        frame["base_quality"].to_numpy(),
    )

    latency = np.where(
        choose_reason,
        frame["reason_path_total_latency_ms"].to_numpy(),
        frame["stop_path_total_latency_ms"].to_numpy(),
    )

    energy = np.where(
        choose_reason,
        frame["reason_path_total_energy_j"].to_numpy(),
        frame["stop_path_total_energy_j"].to_numpy(),
    )

    return {
        "mean_quality": float(quality.mean()),
        "mean_latency_ms": float(latency.mean()),
        "mean_energy_j": float(energy.mean()),
        "stop_count": int((~choose_reason).sum()),
        "reason_count": int(choose_reason.sum()),
    }

print("\nVALIDATION")
print("Always STOP:", round(val["base_quality"].mean(), 4))
print("Always REASON:", round(val["reason_quality"].mean(), 4))
print("Router:", evaluate(val, pred))

# Freeze the model configuration after validation.
# Retrain on train+validation before final test.
development = df[df["split"].isin(["train", "validation"])]

final_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=ALPHA),
)

final_model.fit(
    features(development),
    development["reason_quality"] - development["base_quality"],
)

test_pred = final_model.predict(features(test))
test_result = evaluate(test, test_pred)

print("\nHELD-OUT TEST")
print("Always STOP:", round(test["base_quality"].mean(), 4))
print("Always REASON:", round(test["reason_quality"].mean(), 4))
print("Router:", test_result)

joblib.dump(
    final_model,
    OUT / "gsm8k_router.joblib",
)

with open(OUT / "gsm8k_router_config.json", "w") as f:
    json.dump({
        "lambda": LAMBDA,
        "alpha": ALPHA,
        "cost_reference_ms": cost_reference,
        "features": list(features(df).columns),
        "train_count": len(train),
        "validation_count": len(val),
        "test_count": len(test),
    }, f, indent=2)

test_details = test[
    ["task_id", "question", "ground_truth", "base_answer", "reason_answer"]
].copy()

test_details["predicted_delta_quality"] = test_pred
test_details["chosen_action"] = np.where(
    test_pred > LAMBDA,
    "REASON",
    "STOP",
)

test_details.to_csv(
    OUT / "gsm8k_test_decisions.csv",
    index=False,
)

print("\nSaved GSM8K router and test decisions.")
