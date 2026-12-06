from pathlib import Path

import pandas as pd

from robustcompute.evaluation.splits import (
    assign_splits,
    validate_splits,
)


INPUT_PATH = Path(
    "data/traces/"
    "gsm8k_base_performance_100_task.csv"
)

OUTPUT_PATH = Path(
    "data/traces/"
    "gsm8k_100_split.csv"
)


def main():

    traces = pd.read_csv(
        INPUT_PATH
    )

    split_traces = assign_splits(
        traces,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
        random_state=42,
    )

    validate_splits(
        split_traces
    )

    print("\nSplit sizes")
    print("-----------")

    print(
        split_traces["split"]
        .value_counts()
        .reindex(
            [
                "train",
                "validation",
                "test",
            ]
        )
    )

    print("\nPositive-label rates")
    print("--------------------")

    split_traces["_reason_helps"] = (
        split_traces["delta_reason"] > 0
    ).astype(int)

    print(
        split_traces
        .groupby("split")["_reason_helps"]
        .mean()
        .reindex(
            [
                "train",
                "validation",
                "test",
            ]
        )
    )

    split_traces = split_traces.drop(
        columns="_reason_helps"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_traces.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved split dataset to "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()