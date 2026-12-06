
import numpy as np
import pandas as pd

PATH = "data/processed/hotpot_train_oof_utility.csv"


def main():
    df = pd.read_csv(PATH)

    assert len(df) == 60
    assert df["task_id"].is_unique

    actions = np.array(["STOP", "REASON", "RETRIEVE"])

    for name in ["structured", "combined"]:
        utilities = np.column_stack([
            np.zeros(len(df)),
            df[f"{name}_pred_reason"].to_numpy(),
            df[f"{name}_pred_retrieve"].to_numpy(),
        ])

        df[f"{name}_action"] = actions[
            np.argmax(utilities, axis=1)
        ]

    stops = df[df["combined_action"] == "STOP"].copy()

    stops["f1_saved_vs_retrieve"] = (
        stops["base_f1"] - stops["retrieve_f1"]
    )

    print("COMBINED MODEL: STOP DECISIONS")
    print("=" * 75)

    columns = [
        "task_id",
        "structured_action",
        "base_f1",
        "retrieve_f1",
        "delta_retrieve_f1",
        "combined_pred_retrieve",
        "f1_saved_vs_retrieve",
    ]

    print(
        stops[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSTOP DECISION SUMMARY")
    print("=" * 75)

    print(f"STOP tasks: {len(stops)}")
    print(
        "STOP prevented retrieval damage:",
        int((stops["f1_saved_vs_retrieve"] > 0).sum())
    )
    print(
        "STOP skipped beneficial retrieval:",
        int((stops["f1_saved_vs_retrieve"] < 0).sum())
    )
    print(
        "STOP had no quality effect:",
        int((stops["f1_saved_vs_retrieve"] == 0).sum())
    )

    print(
        "Net F1 saved versus retrieving on these tasks:",
        f"{stops['f1_saved_vs_retrieve'].sum():+.4f}",
    )

    print("\nSTRUCTURED VS COMBINED ACTION CHANGES")
    print("=" * 75)

    changed = df[
        df["structured_action"] != df["combined_action"]
    ]

    print(f"Changed decisions: {len(changed)}")

    print(
        changed[
            [
                "task_id",
                "structured_action",
                "combined_action",
                "base_f1",
                "reason_f1",
                "retrieve_f1",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
