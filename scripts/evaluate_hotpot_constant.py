from pathlib import Path

import numpy as np
import pandas as pd


TRACES = Path("data/traces/hotpotqa_100.csv")
SPLITS = Path("data/splits/hotpotqa_100_split.csv")


def main():
    df = pd.read_csv(TRACES)
    splits = pd.read_csv(SPLITS)

    df = df.merge(
        splits,
        on="task_id",
        validate="one_to_one",
    )

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    mean_reason = train["delta_reason_f1"].mean()
    mean_retrieve = train["delta_retrieve_f1"].mean()

    print("TRAINING ESTIMATES")
    print(f"REASON:   {mean_reason:+.4f}")
    print(f"RETRIEVE: {mean_retrieve:+.4f}")

    predicted_utilities = {
        "STOP": 0.0,
        "REASON": mean_reason,
        "RETRIEVE": mean_retrieve,
    }

    selected_action = max(
        predicted_utilities,
        key=predicted_utilities.get,
    )

    print(f"\nSelected action: {selected_action}")

    action_f1_columns = {
        "STOP": "base_f1",
        "REASON": "reason_f1",
        "RETRIEVE": "retrieve_f1",
    }

    print("\nVALIDATION RESULTS")

    for action, column in action_f1_columns.items():
        print(
            f"Always {action:8s}: "
            f"{val[column].mean():.4f}"
        )

    selected_f1 = val[
        action_f1_columns[selected_action]
    ].mean()

    oracle_f1 = val[
        ["base_f1", "reason_f1", "retrieve_f1"]
    ].max(axis=1).mean()

    print(f"\nConstant policy F1: {selected_f1:.4f}")
    print(f"Quality oracle F1:  {oracle_f1:.4f}")
    print(f"Oracle gap:         {oracle_f1 - selected_f1:.4f}")


if __name__ == "__main__":
    main()