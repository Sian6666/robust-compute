from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


def assign_splits(
    traces: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Assign a fixed stratified train/validation/test split.

    Stratification target:
        y = 1 if REASON improves quality over BASE
        y = 0 otherwise

    Returns a copy of the dataframe containing a new
    'split' column.
    """

    total_fraction = (
        train_fraction
        + validation_fraction
        + test_fraction
    )

    if not np.isclose(total_fraction, 1.0):
        raise ValueError(
            "train_fraction + validation_fraction + "
            "test_fraction must equal 1."
        )

    if "delta_reason" not in traces.columns:
        raise ValueError(
            "Trace dataframe must contain 'delta_reason'."
        )

    if "task_id" not in traces.columns:
        raise ValueError(
            "Trace dataframe must contain 'task_id'."
        )

    if traces["task_id"].duplicated().any():
        raise ValueError(
            "Duplicate task_id values detected."
        )

    result = traces.copy()

    labels = (
        result["delta_reason"].astype(float) > 0
    ).astype(int)

    indices = np.arange(len(result))

    train_indices, temp_indices = train_test_split(
        indices,
        test_size=(
            validation_fraction
            + test_fraction
        ),
        random_state=random_state,
        stratify=labels,
    )

    temp_labels = labels.iloc[temp_indices]

    relative_test_fraction = (
        test_fraction
        / (
            validation_fraction
            + test_fraction
        )
    )

    validation_indices, test_indices = (
        train_test_split(
            temp_indices,
            test_size=relative_test_fraction,
            random_state=random_state,
            stratify=temp_labels,
        )
    )

    result["split"] = ""

    result.loc[
        train_indices,
        "split",
    ] = "train"

    result.loc[
        validation_indices,
        "split",
    ] = "validation"

    result.loc[
        test_indices,
        "split",
    ] = "test"

    return result

def validate_splits(
    traces: pd.DataFrame,
) -> None:

    required = {
        "task_id",
        "delta_reason",
        "split",
    }

    missing = required - set(traces.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    valid_splits = {
        "train",
        "validation",
        "test",
    }

    observed = set(
        traces["split"].unique()
    )

    if not observed.issubset(valid_splits):
        raise ValueError(
            f"Unexpected split values: {observed}"
        )

    if traces["task_id"].duplicated().any():
        raise ValueError(
            "Duplicate task IDs detected."
        )

    if traces["split"].eq("").any():
        raise ValueError(
            "Some rows were not assigned a split."
        )