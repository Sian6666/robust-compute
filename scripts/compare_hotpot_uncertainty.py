
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr


TRACES = "data/traces/hotpotqa_100.csv"
UNCERTAINTY = "data/traces/hotpotqa_80_uncertainty.csv"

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

UNCERTAINTY_FEATURES = [
    "base_max_token_entropy",
    "base_min_selected_token_probability",
    "base_mean_log_probability",
]

TARGETS = [
    "delta_reason_f1",
    "delta_retrieve_f1",
]


def add_text_features(df):
    df = df.copy()

    for column in ["question", "base_answer"]:
        text = df[column].fillna("").astype(str)

        df[f"{column}_chars"] = text.str.len()
        df[f"{column}_words"] = text.str.split().str.len()

    return df


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


def safe_spearman(a, b):
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return float("nan")

    return float(spearmanr(a, b).statistic)


def evaluate(df, features, label):
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    predictions = {}

    print(f"\n{label} ({len(features)} features)")

    for action, target in [
        ("REASON", "delta_reason_f1"),
        ("RETRIEVE", "delta_retrieve_f1"),
    ]:
        model = build_model()

        model.fit(
            train[features],
            train[target],
        )

        pred = model.predict(val[features])

        predictions[action] = pred

        mae = mean_absolute_error(
            val[target],
            pred,
        )

        rho = safe_spearman(
            pred,
            val[target].to_numpy(),
        )

        print(
            f"  {action:<8} "
            f"MAE={mae:.4f} "
            f"Spearman={rho:+.4f}"
        )

    utilities = np.column_stack([
        np.zeros(len(val)),
        predictions["REASON"],
        predictions["RETRIEVE"],
    ])

    choices = np.argmax(utilities, axis=1)

    if label == "Combined":
        diagnostic = pd.DataFrame({
            "task_id": val["task_id"].to_numpy(),
            "pred_reason": predictions["REASON"],
            "pred_retrieve": predictions["RETRIEVE"],
            "actual_reason": val["delta_reason_f1"].to_numpy(),
            "actual_retrieve": val["delta_retrieve_f1"].to_numpy(),
        })

        diagnostic["retrieve_margin"] = (
            diagnostic["pred_retrieve"]
            - np.maximum(0, diagnostic["pred_reason"])
        )

        print("\n  COMBINED MODEL DIAGNOSTICS")

        for action in ["reason", "retrieve"]:
            pred = diagnostic[f"pred_{action}"]

            print(
                f"  {action.upper()} predictions: "
                f"min={pred.min():+.4f}, "
                f"mean={pred.mean():+.4f}, "
                f"max={pred.max():+.4f}"
            )

        print(
            "\n  RETRIEVE margin over best alternative:"
        )

        print(
            diagnostic["retrieve_margin"].describe().round(4)
        )

        print("\n  Tasks with smallest RETRIEVE margins:")

        print(
            diagnostic.sort_values("retrieve_margin")
            .head(10)
            .round(4)
            .to_string(index=False)
        )

        print("\n  SELECTIVE RETRIEVAL DIAGNOSTIC")
        print("  (STOP vs RETRIEVE only; REASON excluded)")

        ranked = diagnostic.sort_values(
            "pred_retrieve",
            ascending=False,
        )

        base_f1 = val.set_index("task_id")["base_f1"]
        retrieve_f1 = val.set_index("task_id")["retrieve_f1"]

        for k in [0, 2, 4, 6, 8, 10, 15, 20]:
            selected = set(ranked.head(k)["task_id"])

            achieved = []

            for task_id in val["task_id"]:
                if task_id in selected:
                    achieved.append(retrieve_f1.loc[task_id])
                else:
                    achieved.append(base_f1.loc[task_id])

            print(
                f"  k={k:2d} "
                f"retrieval={k / len(val):5.0%} "
                f"mean_F1={np.mean(achieved):.4f}"
            )

        print("\n  TOP-8 RETRIEVAL BREAKDOWN")

        top8 = ranked.head(8).copy()

        top8["actual_delta_f1"] = (
            top8["actual_retrieve"]
        )

        print(
            top8[
                [
                    "task_id",
                    "pred_retrieve",
                    "actual_delta_f1",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

        gains = top8["actual_delta_f1"]

        print(f"\n  Improved:  {(gains > 0).sum()}")
        print(f"  Unchanged: {(gains == 0).sum()}")
        print(f"  Worsened:  {(gains < 0).sum()}")

        print(f"  Total ΔF1: {gains.sum():+.4f}")
        print(f"  Mean ΔF1:  {gains.mean():+.4f}")

    quality = np.column_stack([
        val["base_f1"].to_numpy(),
        val["reason_f1"].to_numpy(),
        val["retrieve_f1"].to_numpy(),
    ])

    achieved = quality[
        np.arange(len(val)),
        choices,
    ]

    action_names = np.array([
        "STOP",
        "REASON",
        "RETRIEVE",
    ])

    names, counts = np.unique(
        action_names[choices],
        return_counts=True,
    )

    print(f"  Routing F1: {achieved.mean():.4f}")
    print(f"  Actions: {dict(zip(names, counts))}")


def main():
    traces = pd.read_csv(TRACES)
    uncertainty = pd.read_csv(UNCERTAINTY)

    # Merge only the 80 development tasks.
    df = uncertainty.merge(
        traces,
        on="task_id",
        validate="one_to_one",
    )

    assert len(df) == 80
    assert set(df["split"]) == {"train", "val"}
    assert df["task_id"].is_unique

    for check in [
        "base_exact_match",
        "base_token_match",
        "base_uncertainty_step_match",
    ]:
        assert df[check].all()

    df = add_text_features(df)

    print("HOTPOTQA UNCERTAINTY FEATURE COMPARISON")
    print("=" * 65)

    evaluate(
        df,
        STRUCTURED,
        "Structured",
    )

    evaluate(
        df,
        UNCERTAINTY_FEATURES,
        "Uncertainty",
    )

    evaluate(
        df,
        STRUCTURED + UNCERTAINTY_FEATURES,
        "Combined",
    )

    val = df[df["split"] == "val"]

    print("\nVALIDATION REFERENCES")
    print(f"Always STOP: {val['base_f1'].mean():.4f}")
    print(f"Always RETRIEVE: {val['retrieve_f1'].mean():.4f}")

    oracle = val[
        ["base_f1", "reason_f1", "retrieve_f1"]
    ].max(axis=1).mean()

    print(f"Quality oracle: {oracle:.4f}")


if __name__ == "__main__":
    main()
