from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from scipy.stats import spearmanr

TRACES = Path("data/traces/hotpotqa_100.csv")
SPLITS = Path("data/splits/hotpotqa_100_split.csv")


def make_features(df):
    x = pd.DataFrame(index=df.index)

    for field in ["question", "base_answer"]:
        text = df[field].fillna("").astype(str)

        x[f"{field}_chars"] = text.str.len()
        x[f"{field}_words"] = text.str.split().str.len()

    numeric = [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_energy_j",
        "base_avg_power_w",
        "base_peak_memory_mb",
    ]

    for field in numeric:
        x[field] = pd.to_numeric(
            df[field],
            errors="coerce",
        )

    return x


def main():
    df = pd.read_csv(TRACES).merge(
        pd.read_csv(SPLITS),
        on="task_id",
        validate="one_to_one",
    )

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    x_train = make_features(train)
    x_val = make_features(val)

    predictions = {}

    for action in ["reason", "retrieve"]:
        target = f"delta_{action}_f1"

        y_train = train[target].to_numpy()
        y_val = val[target].to_numpy()

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=10.0),
        )

        model.fit(x_train, y_train)

        pred = model.predict(x_val)
        predictions[action] = pred

        constant = np.full_like(
            y_val,
            y_train.mean(),
        )

        print(f"\n{action.upper()}")
        print(
            "Constant MAE:",
            round(mean_absolute_error(y_val, constant), 4),
        )
        print(
            "Ridge MAE:   ",
            round(mean_absolute_error(y_val, pred), 4),
        )

    # STOP has zero incremental quality.
    utility = np.column_stack([
        np.zeros(len(val)),
        predictions["reason"],
        predictions["retrieve"],
    ])

    action_names = np.array([
        "STOP",
        "REASON",
        "RETRIEVE",
    ])

    selected = action_names[utility.argmax(axis=1)]

    outcomes = np.column_stack([
        val["base_f1"].to_numpy(),
        val["reason_f1"].to_numpy(),
        val["retrieve_f1"].to_numpy(),
    ])

    chosen_indices = utility.argmax(axis=1)

    achieved = outcomes[
        np.arange(len(val)),
        chosen_indices,
    ]

    print("\nROUTING RESULTS")
    print("Mean F1:", round(achieved.mean(), 4))
    print("Actions:")
    print(pd.Series(selected).value_counts())

    print("\nPREDICTED UTILITY DISTRIBUTIONS")

    for action in ["reason", "retrieve"]:
        values = predictions[action]

        print(f"\n{action.upper()}")
        print(f"Minimum: {values.min():+.4f}")
        print(f"Mean:    {values.mean():+.4f}")
        print(f"Maximum: {values.max():+.4f}")
        print(f"Positive predictions: {(values > 0).sum()}/20")

    print("\nRETRIEVE PREDICTION VS ACTUAL")

    diagnostics = pd.DataFrame({
        "task_id": val["task_id"].to_numpy(),
        "pred_retrieve": predictions["retrieve"],
        "actual_retrieve": val["delta_retrieve_f1"].to_numpy(),
        "pred_reason": predictions["reason"],
        "actual_reason": val["delta_reason_f1"].to_numpy(),
    })

    print(
        diagnostics.sort_values("pred_retrieve")[
            [
                "task_id",
                "pred_retrieve",
                "actual_retrieve",
                "pred_reason",
                "actual_reason",
            ]
        ].to_string(index=False)
    )

    print("\nRETRIEVAL RANKING DIAGNOSTICS")

    pred = predictions["retrieve"]
    actual = val["delta_retrieve_f1"].to_numpy()

    rho, p_value = spearmanr(pred, actual)

    print(f"Spearman correlation: {rho:.4f}")
    print(f"Spearman p-value:     {p_value:.4f}")

    ranking = np.argsort(-pred)

    base = val["base_f1"].to_numpy()
    retrieve = val["retrieve_f1"].to_numpy()

    print("\nTOP-K RETRIEVAL POLICIES")

    print(f"{'K':>4} {'Mean F1':>10} {'Retrieval %':>12}")

    for k in [0, 2, 4, 6, 8, 10, 15, 20]:
        chosen = base.copy()

        chosen[ranking[:k]] = retrieve[ranking[:k]]

        print(
            f"{k:4d} "
            f"{chosen.mean():10.4f} "
            f"{100 * k / len(val):11.1f}%"
        )

    print("\nRANDOM POLICY EXPECTATION")

    mean_base = base.mean()
    mean_delta = actual.mean()

    for k in [0, 2, 4, 6, 8, 10, 15, 20]:
        expected_f1 = mean_base + (k / len(val)) * mean_delta

        print(
            f"k={k:2d}: "
            f"Expected mean F1 = {expected_f1:.4f}"
        )

if __name__ == "__main__":
    main()