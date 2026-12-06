from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path("data/traces/hotpotqa_100.csv")
OUTPUT = Path("data/splits/hotpotqa_100_split.csv")

SEED = 42


def main():
    df = pd.read_csv(SOURCE)

    assert len(df) == 100
    assert df["task_id"].is_unique

    rng = np.random.default_rng(SEED)

    indices = rng.permutation(len(df))

    split = np.empty(len(df), dtype=object)

    split[indices[:60]] = "train"
    split[indices[60:80]] = "val"
    split[indices[80:]] = "test"

    result = pd.DataFrame({
        "task_id": df["task_id"],
        "split": split,
    })

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT,
        index=False,
    )

    print(result["split"].value_counts())

    print("\nTarget means by split:")

    merged = df.merge(
        result,
        on="task_id",
        validate="one_to_one",
    )

    print(
        merged.groupby("split")[
            [
                "delta_reason_f1",
                "delta_retrieve_f1",
            ]
        ].mean()
    )

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()