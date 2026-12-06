from pathlib import Path

import pandas as pd


PILOT_PATH = Path(
    "data/traces/gsm8k_base_performance_100_task.csv"
)

NEW_PATH = Path(
    "data/traces/gsm8k_tasks_100_499.csv"
)

OUTPUT_PATH = Path(
    "data/traces/gsm8k_500.csv"
)


def main():
    pilot = pd.read_csv(PILOT_PATH)
    new = pd.read_csv(NEW_PATH)

    print("Pilot rows:", len(pilot))
    print("New rows:  ", len(new))

    # Schema must be identical.
    if list(pilot.columns) != list(new.columns):
        raise ValueError(
            "Pilot and new trace schemas differ."
        )

    combined = pd.concat(
        [pilot, new],
        ignore_index=True,
    )

    # -----------------------------
    # Integrity checks
    # -----------------------------

    if len(combined) != 500:
        raise ValueError(
            f"Expected 500 rows, got {len(combined)}."
        )

    if combined["task_id"].nunique() != 500:
        duplicates = combined.loc[
            combined["task_id"].duplicated(
                keep=False
            ),
            "task_id",
        ]

        raise ValueError(
            "Duplicate task IDs detected:\n"
            f"{duplicates.to_string(index=False)}"
        )

    if combined.isna().any().any():
        raise ValueError(
            "Missing values detected."
        )

    expected_delta = (
        combined["reason_quality"]
        - combined["base_quality"]
    )

    if not (
        combined["delta_reason"]
        == expected_delta
    ).all():
        raise ValueError(
            "delta_reason consistency failure."
        )

    if not (
        combined["stop_quality"]
        == combined["base_quality"]
    ).all():
        raise ValueError(
            "STOP quality consistency failure."
        )

    # -----------------------------
    # Summary
    # -----------------------------

    print("\n500-TRACE SUMMARY")
    print("-----------------")

    print(
        f"BASE accuracy:   "
        f"{combined['base_quality'].mean():.4f}"
    )

    print(
        f"REASON accuracy: "
        f"{combined['reason_quality'].mean():.4f}"
    )

    print(
        "\nMarginal REASON distribution:"
    )

    print(
        combined["delta_reason"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nMarginal REASON proportions:"
    )

    print(
        combined["delta_reason"]
        .value_counts(normalize=True)
        .sort_index()
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved frozen dataset to:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()