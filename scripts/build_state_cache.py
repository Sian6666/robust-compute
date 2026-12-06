from pathlib import Path

import numpy as np
import pandas as pd

from robustcompute.evaluation import splits
from robustcompute.state.state_builder import StateBuilder


TRACE_PATH = Path(
    "data/traces/gsm8k_500_split.csv"
)

OUTPUT_PATH = Path(
    "data/states/gsm8k_500_states.npz"
)


def main():
    traces = pd.read_csv(TRACE_PATH)

    print(f"Loaded {len(traces)} traces.")

    state_builder = StateBuilder()

    # ---------------------------------------
    # Structured features
    # ---------------------------------------

    print("Building structured features...")

    structured = np.vstack([
        state_builder.build_structured_from_trace(row)
        for _, row in traces.iterrows()
    ]).astype(np.float32)

    # ---------------------------------------
    # Semantic embeddings
    # ---------------------------------------

    print("Building semantic embeddings...")

    questions = (
        traces["question"]
        .astype(str)
        .tolist()
    )

    embeddings = (
        state_builder.embedding_model.encode(
            questions,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        .astype(np.float32)
    )

    # ---------------------------------------
    # Combined representation
    # ---------------------------------------

    combined = np.concatenate(
        [embeddings, structured],
        axis=1,
    ).astype(np.float32)

    # ---------------------------------------
    # Labels / metadata
    # ---------------------------------------

    labels = (
        traces["delta_reason"].to_numpy(
            dtype=float
        ) > 0
    ).astype(np.int64)

    task_ids = np.asarray(
        traces["task_id"].astype(str).tolist(),
        dtype=str,
    )

    splits = np.asarray(
        traces["split"].astype(str).tolist(),
        dtype=str,
    )

    # ---------------------------------------
    # Sanity checks
    # ---------------------------------------

    print("\nCache dtypes")
    print("------------")
    print("Structured:", structured.dtype)
    print("Embeddings:", embeddings.dtype)
    print("Combined:  ", combined.dtype)
    print("Labels:    ", labels.dtype)
    print("Task IDs:  ", task_ids.dtype)
    print("Splits:    ", splits.dtype)

    assert task_ids.dtype.kind in {"U", "S"}
    assert splits.dtype.kind in {"U", "S"}

    assert structured.shape == (500, 24)
    assert embeddings.shape == (500, 384)
    assert combined.shape == (500, 408)

    assert labels.shape == (500,)
    assert task_ids.shape == (500,)
    assert splits.shape == (500,)

    print("\nShapes")
    print("------")
    print("Structured:", structured.shape)
    print("Embeddings:", embeddings.shape)
    print("Combined:  ", combined.shape)

    print("\nLabels")
    print("------")
    print(
        "Positive:",
        int(labels.sum()),
    )
    print(
        "Negative:",
        int(len(labels) - labels.sum()),
    )

    # ---------------------------------------
    # Save
    # ---------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        OUTPUT_PATH,
        structured=structured,
        embeddings=embeddings,
        combined=combined,
        labels=labels,
        task_ids=task_ids,
        splits=splits,
    )

    print(
        f"\nSaved state cache to:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()