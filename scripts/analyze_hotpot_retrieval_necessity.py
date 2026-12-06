
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


PATH = "data/processed/hotpot_train_oof_utility.csv"


def evaluate(name, scores, labels):
    if labels.nunique() < 2:
        print(f"{name}: insufficient class variation")
        return

    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)

    print(
        f"{name:<12} "
        f"ROC-AUC={auc:.4f} "
        f"AP={ap:.4f}"
    )


def main():
    df = pd.read_csv(PATH)

    assert len(df) == 60
    assert df["task_id"].is_unique

    improved = (df["delta_retrieve_f1"] > 0).astype(int)
    worsened = (df["delta_retrieve_f1"] < 0).astype(int)
    unchanged = (df["delta_retrieve_f1"] == 0).astype(int)

    print("RETRIEVAL OUTCOME DISTRIBUTION")
    print("=" * 55)

    print(f"Improved:  {improved.sum()}")
    print(f"Unchanged: {unchanged.sum()}")
    print(f"Worsened:  {worsened.sum()}")
    print(f"Positive rate: {improved.mean():.4f}")

    print("\nPREDICTING RETRIEVAL IMPROVEMENT")
    print("=" * 55)

    for name in ["structured", "combined"]:
        scores = df[f"{name}_pred_retrieve"]

        evaluate(name, scores, improved)

    print("\nPREDICTING RETRIEVAL DAMAGE")
    print("=" * 55)

    for name in ["structured", "combined"]:
        # Lower predicted utility should indicate greater damage risk.
        scores = -df[f"{name}_pred_retrieve"]

        evaluate(name, scores, worsened)

    print("\nMEAN PREDICTED UTILITY BY ACTUAL OUTCOME")
    print("=" * 55)

    df["outcome"] = np.select(
        [
            improved == 1,
            worsened == 1,
        ],
        [
            "IMPROVED",
            "WORSENED",
        ],
        default="UNCHANGED",
    )

    print(
        df.groupby("outcome")[
            [
                "structured_pred_retrieve",
                "combined_pred_retrieve",
            ]
        ]
        .agg(["mean", "median"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
