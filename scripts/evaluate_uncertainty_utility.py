from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TRACE_PATH = Path(
    "data/traces/gsm8k_500_uncertainty.csv"
)

STATE_PATH = Path(
    "data/states/gsm8k_500_states.npz"
)


UNCERTAINTY_COLUMNS = [
    "base_mean_token_entropy",
    "base_max_token_entropy",
    "base_min_token_entropy",
    "base_std_token_entropy",
    "base_mean_logit_margin",
    "base_min_logit_margin",
    "base_std_logit_margin",
    "base_mean_selected_token_probability",
    "base_min_selected_token_probability",
    "base_sequence_log_probability",
    "base_mean_log_probability",
    "base_perplexity",
]


def build_model():
    return Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ])


def evaluate(
    name,
    x_train,
    y_train,
    x_val,
    y_val,
):
    model = build_model()

    model.fit(
        x_train,
        y_train,
    )

    probabilities = model.predict_proba(
        x_val
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_val,
            predictions,
        )
    )

    auc = roc_auc_score(
        y_val,
        probabilities,
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
    )

    print("\n" + "=" * 72)
    print(name)
    print("=" * 72)

    print(
        f"Dimensions:        "
        f"{x_train.shape[1]}"
    )

    print(
        f"Accuracy:          "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"ROC-AUC:           "
        f"{auc:.4f}"
    )

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "name": name,
        "dimensions": x_train.shape[1],
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "roc_auc": auc,
    }


def main():

    # ==================================================
    # LOAD TRACE + STATE DATA
    # ==================================================

    traces = pd.read_csv(
        TRACE_PATH
    )

    states = np.load(
        STATE_PATH,
        allow_pickle=False,
    )

    structured = states["structured"]
    embeddings = states["embeddings"]

    state_task_ids = (
        states["task_ids"]
        .astype(str)
    )

    state_splits = (
        states["splits"]
        .astype(str)
    )

    assert len(traces) == 500
    assert structured.shape == (500, 24)
    assert embeddings.shape == (500, 384)

    # ==================================================
    # ALIGN TRACE ROWS TO STATE CACHE
    # ==================================================

    trace_lookup = (
        traces
        .assign(
            task_id=traces[
                "task_id"
            ].astype(str)
        )
        .set_index("task_id")
    )

    missing = [
        task_id
        for task_id in state_task_ids
        if task_id not in trace_lookup.index
    ]

    if missing:
        raise RuntimeError(
            "Missing task IDs in augmented trace: "
            f"{missing[:10]}"
        )

    aligned = trace_lookup.loc[
        state_task_ids
    ].reset_index()

    # Strong consistency check:
    # cached split must equal trace split.
    trace_splits = (
        aligned["split"]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        state_splits,
        trace_splits,
    ):
        raise RuntimeError(
            "Split mismatch between state cache "
            "and augmented trace."
        )

    # ==================================================
    # TARGET
    # ==================================================

    labels = (
        aligned["delta_reason"]
        .to_numpy()
        > 0
    ).astype(np.int64)

    # ==================================================
    # UNCERTAINTY MATRIX
    # ==================================================

    uncertainty = (
        aligned[
            UNCERTAINTY_COLUMNS
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    assert uncertainty.shape == (
        500,
        len(UNCERTAINTY_COLUMNS),
    )

    if not np.isfinite(
        uncertainty
    ).all():
        raise RuntimeError(
            "Uncertainty matrix contains "
            "NaN or infinite values."
        )

    # ==================================================
    # SPLIT MASKS
    # ==================================================

    train_mask = (
        state_splits == "train"
    )

    val_mask = (
        state_splits == "validation"
    )

    test_mask = (
        state_splits == "test"
    )

    print("=" * 72)
    print("UNCERTAINTY-AWARE UTILITY EVALUATION")
    print("=" * 72)

    print(
        f"Train:      "
        f"{train_mask.sum()}"
    )

    print(
        f"Validation: "
        f"{val_mask.sum()}"
    )

    print(
        f"Test:       "
        f"{test_mask.sum()} "
        f"(NOT USED)"
    )

    # ==================================================
    # REPRESENTATIONS
    # ==================================================

    representations = {
        "UNCERTAINTY ONLY":
            uncertainty,

        "STRUCTURED + UNCERTAINTY":
            np.concatenate(
                [
                    structured,
                    uncertainty,
                ],
                axis=1,
            ),

        "EMBEDDING + UNCERTAINTY":
            np.concatenate(
                [
                    embeddings,
                    uncertainty,
                ],
                axis=1,
            ),

        "COMBINED + UNCERTAINTY":
            np.concatenate(
                [
                    structured,
                    embeddings,
                    uncertainty,
                ],
                axis=1,
            ),
    }

    results = []

    for name, features in (
        representations.items()
    ):

        result = evaluate(
            name=name,

            x_train=features[
                train_mask
            ],

            y_train=labels[
                train_mask
            ],

            x_val=features[
                val_mask
            ],

            y_val=labels[
                val_mask
            ],
        )

        results.append(result)

    # ==================================================
    # SUMMARY
    # ==================================================

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)

    summary = pd.DataFrame(
        results
    ).sort_values(
        "roc_auc",
        ascending=False,
    )

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print(
        "\nTest set was not accessed "
        "during model fitting or evaluation."
    )


if __name__ == "__main__":
    main()