
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path("data/traces")
OUT = Path("results/router")
OUT.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.05

NUMERIC_FEATURES = [
    "question_chars",
    "question_words",
    "question_numbers",
    "answer_chars",
    "answer_words",
    "base_input_tokens",
    "base_output_tokens",
    "base_latency_ms",
    "base_avg_power_w",
    "base_energy_j",
    "base_peak_memory_mb",
    "base_avg_gpu_utilization",
]

TEXT_FEATURE = "combined_text"


def prepare(df):
    x = pd.DataFrame(index=df.index)

    q = df["question"].fillna("").astype(str)
    a = df["base_answer"].fillna("").astype(str)

    x["combined_text"] = (
        "QUESTION: " + q + " BASE ANSWER: " + a
    )

    x["question_chars"] = q.str.len()
    x["question_words"] = q.str.split().str.len()
    x["question_numbers"] = q.str.count(r"\d+")
    x["answer_chars"] = a.str.len()
    x["answer_words"] = a.str.split().str.len()

    for col in [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_avg_power_w",
        "base_energy_j",
        "base_peak_memory_mb",
        "base_avg_gpu_utilization",
    ]:
        x[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    return x


def task_classifier():
    features = ColumnTransformer([
        (
            "text",
            TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=2,
            ),
            TEXT_FEATURE,
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            NUMERIC_FEATURES,
        ),
    ])

    return Pipeline([
        ("features", features),
        ("model", LogisticRegression(max_iter=2000)),
    ])


def gain_regressor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])


def build_gain_features(x, prob_hotpot):
    numeric = x[NUMERIC_FEATURES].copy()
    numeric["prob_hotpot"] = prob_hotpot
    numeric["prob_gsm"] = 1.0 - prob_hotpot
    return numeric


def main():
    gsm = pd.read_csv(
        ROOT / "gsm8k_500_uncertainty.csv"
    )
    hotpot_new = pd.read_csv(
        ROOT / "hotpotqa_100_299.csv"
    )
    hotpot_original = pd.read_csv(
        ROOT / "hotpotqa_100.csv"
    )
    hotpot_split = pd.read_csv(
        "data/splits/hotpotqa_100_split.csv"
    )

    hotpot_original = hotpot_original.merge(
        hotpot_split[["task_id", "split"]],
        on="task_id",
        validate="one_to_one",
    )

    gsm_dev = gsm[
        gsm["split"].isin(["train", "validation"])
    ].copy()
    gsm_test = gsm[gsm["split"] == "test"].copy()

    # All 200 newly collected HotpotQA tasks are development data.
    hotpot_dev = hotpot_new.copy()
    hotpot_test = hotpot_original[
        hotpot_original["split"] == "test"
    ].copy()

    assert len(gsm_dev) == 425
    assert len(gsm_test) == 75
    assert len(hotpot_dev) == 200
    assert len(hotpot_test) == 20

    assert set(hotpot_dev.task_id).isdisjoint(
        set(hotpot_test.task_id)
    )

    for frame, label in [
        (gsm_dev, 0),
        (gsm_test, 0),
        (hotpot_dev, 1),
        (hotpot_test, 1),
    ]:
        frame["task_label"] = label

    gsm_dev["reason_gain"] = (
        gsm_dev["reason_quality"]
        - gsm_dev["base_quality"]
    )
    gsm_test["reason_gain"] = (
        gsm_test["reason_quality"]
        - gsm_test["base_quality"]
    )

    for frame in [hotpot_dev, hotpot_test]:
        frame["reason_gain"] = (
            frame["reason_f1"] - frame["base_f1"]
        )
        frame["retrieve_gain"] = (
            frame["retrieve_f1"] - frame["base_f1"]
        )

    dev = pd.concat(
        [gsm_dev, hotpot_dev],
        ignore_index=True,
    )
    test = pd.concat(
        [gsm_test, hotpot_test],
        ignore_index=True,
    )

    x_dev = prepare(dev)
    x_test = prepare(test)

    y_task = dev["task_label"].to_numpy()

    # Out-of-fold task probabilities prevent using in-sample
    # classifier predictions to train the gain model.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    classifier = task_classifier()

    oof_prob = cross_val_predict(
        classifier,
        x_dev,
        y_task,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    classifier.fit(x_dev, y_task)

    test_prob = classifier.predict_proba(x_test)[:, 1]

    print("\nTASK CLASSIFICATION")
    print(
        "Test accuracy:",
        round(
            accuracy_score(
                test["task_label"],
                test_prob >= 0.5,
            ),
            4,
        ),
    )
    print(
        classification_report(
            test["task_label"],
            test_prob >= 0.5,
            target_names=["GSM8K", "HotpotQA"],
            zero_division=0,
        )
    )

    gain_dev = build_gain_features(x_dev, oof_prob)
    gain_test = build_gain_features(x_test, test_prob)

    reason_model = gain_regressor()
    reason_model.fit(
        gain_dev,
        dev["reason_gain"],
    )

    pred_reason = reason_model.predict(gain_test)

    print("\nSHARED REASON PREDICTOR")
    print(
        "Overall test MAE:",
        round(
            mean_absolute_error(
                test["reason_gain"],
                pred_reason,
            ),
            4,
        ),
    )

    # Retrieval is only supervised on HotpotQA.
    hotpot_dev_mask = (
        dev["task_label"].to_numpy() == 1
    )

    retrieve_model = gain_regressor()
    retrieve_model.fit(
        gain_dev.loc[hotpot_dev_mask],
        dev.loc[
            hotpot_dev_mask, "retrieve_gain"
        ],
    )

    pred_retrieve = retrieve_model.predict(gain_test)

    # For this first experiment, the classifier determines
    # which actions have available outcome supervision.
    inferred_hotpot = test_prob >= 0.5

    predictions = test[[
        "dataset",
        "task_id",
        "question",
        "base_answer",
    ]].copy()

    predictions["true_task"] = test["task_label"].to_numpy()
    predictions["prob_hotpot"] = test_prob
    predictions["pred_reason_gain"] = pred_reason
    predictions["pred_retrieve_gain"] = pred_retrieve

    # Normalized cost proxy for first-pass routing.
    # This is NOT a measured per-task cost predictor.
    reason_cost = 1.0
    retrieve_cost = 0.01

    utility_stop = np.zeros(len(test))
    utility_reason = pred_reason - LAMBDA * reason_cost

    utility_retrieve = (
        pred_retrieve - LAMBDA * retrieve_cost
    )

    # Mask RETRIEVE when task classification predicts GSM8K,
    # since GSM8K retrieval outcomes were not collected.
    utility_retrieve = np.where(
        inferred_hotpot,
        utility_retrieve,
        -np.inf,
    )

    utility_matrix = np.column_stack([
        utility_stop,
        utility_reason,
        utility_retrieve,
    ])

    action_names = np.array([
        "STOP",
        "REASON",
        "RETRIEVE",
    ])

    predictions["action"] = action_names[
        np.argmax(utility_matrix, axis=1)
    ]

    # Do not evaluate unsupported counterfactual actions.
    predictions["evaluable"] = ~(
        (test["task_label"].to_numpy() == 0)
        & (predictions["action"].to_numpy() == "RETRIEVE")
    )

    actual_base = np.where(
        test["task_label"].to_numpy() == 0,
        test["base_quality"].fillna(0),
        test["base_f1"].fillna(0),
    )

    actual_reason = np.where(
        test["task_label"].to_numpy() == 0,
        test["reason_quality"].fillna(0),
        test["reason_f1"].fillna(0),
    )

    actual_retrieve = pd.to_numeric(
        test.get(
            "retrieve_f1",
            pd.Series(np.nan, index=test.index),
        ),
        errors="coerce",
    ).to_numpy()

    actual_quality = np.select(
        [
            predictions["action"].to_numpy() == "STOP",
            predictions["action"].to_numpy() == "REASON",
            predictions["action"].to_numpy() == "RETRIEVE",
        ],
        [
            actual_base,
            actual_reason,
            actual_retrieve,
        ],
        default=np.nan,
    )

    predictions["actual_quality"] = actual_quality

    print("\nUNIFIED ROUTER — HELD-OUT TEST")
    for task_name, task_label in [
        ("GSM8K", 0),
        ("HotpotQA", 1),
    ]:
        mask = test["task_label"].to_numpy() == task_label
        subset = predictions.loc[mask]

        print(f"\n{task_name}")
        print("Actions:")
        print(subset["action"].value_counts().to_string())
        print(
            "Mean quality:",
            round(subset["actual_quality"].mean(), 4),
        )
        print(
            "Evaluable:",
            int(subset["evaluable"].sum()),
            "/",
            len(subset),
        )

    joblib.dump(
        {
            "classifier": classifier,
            "reason_model": reason_model,
            "retrieve_model": retrieve_model,
            "numeric_features": NUMERIC_FEATURES,
            "lambda": LAMBDA,
            "reason_cost": reason_cost,
            "retrieve_cost": retrieve_cost,
        },
        OUT / "unified_router.joblib",
    )

    predictions.to_csv(
        OUT / "unified_test_decisions.csv",
        index=False,
    )

    print("\nSaved unified router and test decisions.")


if __name__ == "__main__":
    main()
