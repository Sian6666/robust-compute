from __future__ import annotations

import numpy as np
import pandas as pd

from robustcompute.state.state_builder import StateBuilder


def build_reason_utility_dataset(
    traces,
    state_builder,
    feature_mode="combined",
):

    X = []
    y = []

    for _, row in traces.iterrows():

        if feature_mode == "structured":
            state = (
                state_builder
                .build_structured_from_trace(row)
            )

        elif feature_mode == "embedding":
            question = str(row["question"])

            state = (
                state_builder.embedding_model.encode(
                    question,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                .astype(np.float32)
            )

        elif feature_mode == "combined":
            state = (
                state_builder.build_from_trace(row)
            )

        else:
            raise ValueError(
                f"Unknown feature_mode: {feature_mode}"
            )

        delta_reason = float(
            row["delta_reason"]
        )

        X.append(state)
        y.append(
            int(delta_reason > 0)
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
    )