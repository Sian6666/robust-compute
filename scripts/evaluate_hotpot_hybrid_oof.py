
import numpy as np
import pandas as pd

PATH = "data/processed/hotpot_train_oof_utility.csv"

ACTIONS = np.array(["STOP", "REASON", "RETRIEVE"])


def evaluate(df, name, reason_column, retrieve_column):
    utilities = np.column_stack([
        np.zeros(len(df)),
        df[reason_column].to_numpy(),
        df[retrieve_column].to_numpy(),
    ])

    choices = np.argmax(utilities, axis=1)

    quality = df[
        ["base_f1", "reason_f1", "retrieve_f1"]
    ].to_numpy()

    achieved = quality[
        np.arange(len(df)),
        choices,
    ]

    selected = ACTIONS[choices]

    counts = {
        action: int((selected == action).sum())
        for action in ACTIONS
    }

    return {
        "policy": name,
        "mean_f1": float(achieved.mean()),
        "stop": counts["STOP"],
        "reason": counts["REASON"],
        "retrieve": counts["RETRIEVE"],
        "retrieval_rate": float(counts["RETRIEVE"] / len(df)),
        "choices": selected,
        "achieved": achieved,
    }


def main():
    df = pd.read_csv(PATH)

    assert len(df) == 60
    assert df["task_id"].is_unique

    configs = [
        (
            "Structured",
            "structured_pred_reason",
            "structured_pred_retrieve",
        ),
        (
            "Combined",
            "combined_pred_reason",
            "combined_pred_retrieve",
        ),
        (
            "Hybrid",
            "combined_pred_reason",
            "structured_pred_retrieve",
        ),
    ]

    results = [
        evaluate(df, *config)
        for config in configs
    ]

    print("OUT-OF-FOLD POLICY COMPARISON")
    print("=" * 76)

    for result in results:
        print(
            f"{result['policy']:<12} "
            f"F1={result['mean_f1']:.4f} "
            f"STOP={result['stop']:2d} "
            f"REASON={result['reason']:2d} "
            f"RETRIEVE={result['retrieve']:2d}"
        )

    print("\nREFERENCES")
    print(f"Always STOP: {df['base_f1'].mean():.4f}")
    print(f"Always RETRIEVE: {df['retrieve_f1'].mean():.4f}")

    oracle = df[
        ["base_f1", "reason_f1", "retrieve_f1"]
    ].max(axis=1).mean()

    print(f"Quality oracle: {oracle:.4f}")

    hybrid = results[2]
    structured = results[0]

    changed = (
        hybrid["choices"] != structured["choices"]
    )

    print("\nHYBRID VS STRUCTURED")
    print("=" * 76)
    print(f"Changed decisions: {changed.sum()}")

    print(
        "Mean F1 difference:",
        f"{hybrid['mean_f1'] - structured['mean_f1']:+.4f}",
    )

    print(
        "Retrieval calls avoided:",
        structured["retrieve"] - hybrid["retrieve"],
    )

    if changed.any():
        detail = df.loc[
            changed,
            [
                "task_id",
                "base_f1",
                "reason_f1",
                "retrieve_f1",
            ],
        ].copy()

        detail["structured_action"] = structured["choices"][changed]
        detail["hybrid_action"] = hybrid["choices"][changed]

        print("\nChanged tasks:")
        print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
