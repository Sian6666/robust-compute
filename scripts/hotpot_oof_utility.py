
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr


TRACES = Path("data/traces/hotpotqa_100.csv")
UNCERTAINTY = Path("data/traces/hotpotqa_80_uncertainty.csv")
OUTPUT = Path("data/processed/hotpot_train_oof_utility.csv")

STRUCTURED = [
    "question_chars",
    "question_words",
    "base_answer_chars",
    "base_answer_words",
    "base_input_tokens",
    "base_output_tokens",
    "base_latency_ms",
    "base_energy_j",
    "base_avg_power_w",
    "base_peak_memory_mb",
]

INTERNAL = [
    "base_max_token_entropy",
    "base_min_selected_token_probability",
    "base_mean_log_probability",
]

TARGETS = [
    "delta_reason_f1",
    "delta_retrieve_f1",
]


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


def add_text_features(df):
    df = df.copy()

    for column in ["question", "base_answer"]:
        text = df[column].fillna("").astype(str)
        df[f"{column}_chars"] = text.str.len()
        df[f"{column}_words"] = text.str.split().str.len()

    return df


def safe_spearman(y_true, y_pred):
    if (
        len(np.unique(y_true)) < 2
        or len(np.unique(y_pred)) < 2
    ):
        return float("nan")

    return float(spearmanr(y_true, y_pred).statistic)


def main():
    traces = pd.read_csv(TRACES)
    uncertainty = pd.read_csv(UNCERTAINTY)

    df = uncertainty.merge(
        traces,
        on="task_id",
        validate="one_to_one",
    )

    train = add_text_features(
        df[df["split"] == "train"].copy()
    )

    assert len(train) == 60
    assert train["task_id"].is_unique
    assert train["base_exact_match"].all()

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    output = train[
        [
            "task_id",
            "base_f1",
            "reason_f1",
            "retrieve_f1",
            *TARGETS,
        ]
    ].copy()

    configurations = {
        "structured": STRUCTURED,
        "combined": STRUCTURED + INTERNAL,
    }

    print("TRAINING-ONLY OUT-OF-FOLD UTILITY")
    print("=" * 65)

    for name, features in configurations.items():
        print(f"\n{name.upper()} ({len(features)} features)")

        for action, target in [
            ("reason", "delta_reason_f1"),
            ("retrieve", "delta_retrieve_f1"),
        ]:
            predictions = cross_val_predict(
                build_model(),
                train[features],
                train[target],
                cv=cv,
            )

            output[f"{name}_pred_{action}"] = predictions

            mae = mean_absolute_error(
                train[target],
                predictions,
            )

            rho = safe_spearman(
                train[target],
                predictions,
            )

            print(
                f"  {action.upper():<8} "
                f"MAE={mae:.4f} "
                f"Spearman={rho:+.4f} "
                f"mean_pred={predictions.mean():+.4f}"
            )

        utilities = np.column_stack([
            np.zeros(len(output)),
            output[f"{name}_pred_reason"],
            output[f"{name}_pred_retrieve"],
        ])

        choices = np.argmax(utilities, axis=1)

        quality = output[
            ["base_f1", "reason_f1", "retrieve_f1"]
        ].to_numpy()

        achieved = quality[
            np.arange(len(output)),
            choices,
        ]

        print(f"  OOF routing F1: {achieved.mean():.4f}")
        print(
            "  Actions:",
            dict(zip(*np.unique(
                np.array(["STOP", "REASON", "RETRIEVE"])[choices],
                return_counts=True,
            ))),
        )

    print(
        f"\nAlways STOP F1: "
        f"{output['base_f1'].mean():.4f}"
    )
    print(
        f"Always RETRIEVE F1: "
        f"{output['retrieve_f1'].mean():.4f}"
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False)

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
