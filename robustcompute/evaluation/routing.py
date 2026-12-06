from __future__ import annotations

import numpy as np
import pandas as pd


STOP = 0
REASON = 1


def evaluate_routing(
    traces: pd.DataFrame,
    decisions: np.ndarray,
) -> dict[str, float]:

    decisions = np.asarray(
        decisions,
        dtype=np.int64,
    )

    if len(decisions) != len(traces):
        raise ValueError(
            "Number of decisions must match "
            "number of traces."
        )

    if not np.isin(
        decisions,
        [STOP, REASON],
    ).all():
        raise ValueError(
            "Decisions must contain only "
            "STOP=0 or REASON=1."
        )

    choose_reason = (
        decisions == REASON
    )

    # ---------------------------------
    # Final quality
    # ---------------------------------

    final_quality = np.where(
        choose_reason,
        traces["reason_quality"].to_numpy(
            dtype=float
        ),
        traces["stop_quality"].to_numpy(
            dtype=float
        ),
    )

    # ---------------------------------
    # Incremental action resources
    # ---------------------------------

    incremental_tokens = np.where(
        choose_reason,
        traces["reason_total_tokens"].to_numpy(
            dtype=float
        ),
        traces[
            "stop_additional_tokens"
        ].to_numpy(dtype=float),
    )

    incremental_latency_ms = np.where(
        choose_reason,
        traces["reason_latency_ms"].to_numpy(
            dtype=float
        ),
        traces[
            "stop_additional_latency_ms"
        ].to_numpy(dtype=float),
    )

    incremental_energy_j = np.where(
        choose_reason,
        traces["reason_energy_j"].to_numpy(
            dtype=float
        ),
        traces[
            "stop_additional_energy_j"
        ].to_numpy(dtype=float),
    )

    # ---------------------------------
    # End-to-end request resources
    # ---------------------------------

    path_total_tokens = np.where(
        choose_reason,
        traces[
            "reason_path_total_tokens"
        ].to_numpy(dtype=float),
        traces[
            "stop_path_total_tokens"
        ].to_numpy(dtype=float),
    )

    path_total_latency_ms = np.where(
        choose_reason,
        traces[
            "reason_path_total_latency_ms"
        ].to_numpy(dtype=float),
        traces[
            "stop_path_total_latency_ms"
        ].to_numpy(dtype=float),
    )

    path_total_energy_j = np.where(
        choose_reason,
        traces[
            "reason_path_total_energy_j"
        ].to_numpy(dtype=float),
        traces[
            "stop_path_total_energy_j"
        ].to_numpy(dtype=float),
    )

    return {
        "n": int(len(traces)),

        "quality": float(
            np.mean(final_quality)
        ),

        "reason_rate": float(
            np.mean(choose_reason)
        ),

        "mean_incremental_tokens": float(
            np.mean(incremental_tokens)
        ),

        "mean_incremental_latency_ms": float(
            np.mean(incremental_latency_ms)
        ),

        "mean_incremental_energy_j": float(
            np.mean(incremental_energy_j)
        ),

        "mean_total_tokens": float(
            np.mean(path_total_tokens)
        ),

        "mean_total_latency_ms": float(
            np.mean(path_total_latency_ms)
        ),

        "mean_total_energy_j": float(
            np.mean(path_total_energy_j)
        ),
    }


def always_stop(
    traces: pd.DataFrame,
) -> np.ndarray:

    return np.full(
        len(traces),
        STOP,
        dtype=np.int64,
    )


def always_reason(
    traces: pd.DataFrame,
) -> np.ndarray:

    return np.full(
        len(traces),
        REASON,
        dtype=np.int64,
    )


def quality_oracle(
    traces: pd.DataFrame,
) -> np.ndarray:
    """
    Counterfactual quality oracle.

    Chooses REASON only when REASON produces strictly
    greater quality than STOP.

    Ties go to STOP because STOP has zero incremental
    inference cost.
    """

    stop_quality = (
        traces["stop_quality"]
        .to_numpy(dtype=float)
    )

    reason_quality = (
        traces["reason_quality"]
        .to_numpy(dtype=float)
    )

    return (
        reason_quality > stop_quality
    ).astype(np.int64)