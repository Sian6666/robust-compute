from pathlib import Path

import numpy as np
import pandas as pd


TRACE_PATH = Path(
    "data/traces/gsm8k_tasks_100_499.csv"
)


def main():
    df = pd.read_csv(TRACE_PATH)

    print("=" * 70)
    print("TRACE INTEGRITY REPORT")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Basic structure
    # --------------------------------------------------

    print("\n[1] BASIC STRUCTURE")
    print(f"Rows:                 {len(df)}")
    print(f"Columns:              {len(df.columns)}")
    print(f"Unique task IDs:      {df['task_id'].nunique()}")
    print(f"Duplicate task IDs:   {df['task_id'].duplicated().sum()}")

    # --------------------------------------------------
    # 2. Missing values
    # --------------------------------------------------

    print("\n[2] MISSING VALUES")

    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print("No missing values.")
    else:
        print(missing)

    # --------------------------------------------------
    # 3. Quality sanity
    # --------------------------------------------------

    print("\n[3] QUALITY")

    print(f"BASE accuracy:        {df['base_quality'].mean():.4f}")
    print(f"STOP accuracy:        {df['stop_quality'].mean():.4f}")
    print(f"REASON accuracy:      {df['reason_quality'].mean():.4f}")

    expected_delta = (
        df["reason_quality"]
        - df["base_quality"]
    )

    delta_mismatches = ~np.isclose(
        df["delta_reason"],
        expected_delta,
    )

    print(
        f"delta_reason errors:  "
        f"{delta_mismatches.sum()}"
    )

    stop_mismatches = ~np.isclose(
        df["stop_quality"],
        df["base_quality"],
    )

    print(
        f"STOP quality errors:  "
        f"{stop_mismatches.sum()}"
    )

    print("\nREASON marginal-quality distribution:")
    print(
        df["delta_reason"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------
    # 4. Impossible / suspicious resource values
    # --------------------------------------------------

    print("\n[4] RESOURCE SANITY")

    nonnegative_columns = [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_cuda_time_ms",
        "base_energy_j",
        "reason_input_tokens",
        "reason_output_tokens",
        "reason_latency_ms",
        "reason_cuda_time_ms",
        "reason_energy_j",
    ]

    for column in nonnegative_columns:
        negative_count = (df[column] < 0).sum()

        print(
            f"{column:<32} "
            f"negative={negative_count}"
        )

    # --------------------------------------------------
    # 5. STOP incremental cost
    # --------------------------------------------------

    print("\n[5] STOP INCREMENTAL COST")

    stop_columns = [
        "stop_additional_tokens",
        "stop_additional_latency_ms",
        "stop_additional_cuda_time_ms",
        "stop_additional_energy_j",
    ]

    for column in stop_columns:
        nonzero = (~np.isclose(df[column], 0)).sum()

        print(
            f"{column:<32} "
            f"nonzero={nonzero}"
        )

    # --------------------------------------------------
    # 6. Path-total consistency
    # --------------------------------------------------

    print("\n[6] PATH-TOTAL CONSISTENCY")

    expected_reason_tokens = (
        df["base_total_tokens"]
        + df["reason_total_tokens"]
    )

    expected_reason_latency = (
        df["base_latency_ms"]
        + df["reason_latency_ms"]
    )

    expected_reason_energy = (
        df["base_energy_j"]
        + df["reason_energy_j"]
    )

    checks = {
        "reason tokens": (
            df["reason_path_total_tokens"],
            expected_reason_tokens,
        ),
        "reason latency": (
            df["reason_path_total_latency_ms"],
            expected_reason_latency,
        ),
        "reason energy": (
            df["reason_path_total_energy_j"],
            expected_reason_energy,
        ),
        "stop tokens": (
            df["stop_path_total_tokens"],
            df["base_total_tokens"],
        ),
        "stop latency": (
            df["stop_path_total_latency_ms"],
            df["base_latency_ms"],
        ),
        "stop energy": (
            df["stop_path_total_energy_j"],
            df["base_energy_j"],
        ),
    }

    for name, (actual, expected) in checks.items():
        mismatches = (
            ~np.isclose(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-5,
            )
        ).sum()

        print(
            f"{name:<24} "
            f"mismatches={mismatches}"
        )

    # --------------------------------------------------
    # 7. Token-limit behavior
    # --------------------------------------------------

    print("\n[7] TOKEN LIMITS")

    base_limit = 96
    reason_limit = 512

    base_at_limit = (
        df["base_output_tokens"] >= base_limit
    ).sum()

    reason_at_limit = (
        df["reason_output_tokens"] >= reason_limit
    ).sum()

    print(
        f"BASE >= {base_limit}:       "
        f"{base_at_limit}/{len(df)}"
    )

    print(
        f"REASON >= {reason_limit}:   "
        f"{reason_at_limit}/{len(df)}"
    )

    # --------------------------------------------------
    # 8. Distribution summary
    # --------------------------------------------------

    print("\n[8] TELEMETRY DISTRIBUTIONS")

    columns = [
        "base_output_tokens",
        "base_latency_ms",
        "base_energy_j",
        "reason_output_tokens",
        "reason_latency_ms",
        "reason_energy_j",
    ]

    summary = df[columns].describe(
        percentiles=[
            0.50,
            0.90,
            0.95,
            0.99,
        ]
    ).T

    print(
        summary[
            [
                "mean",
                "50%",
                "90%",
                "95%",
                "99%",
                "max",
            ]
        ].to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    # --------------------------------------------------
    # 9. Slowest BASE calls
    # --------------------------------------------------

    print("\n[9] 10 SLOWEST BASE CALLS")

    slow_base = (
        df.nlargest(
            10,
            "base_latency_ms",
        )[
            [
                "task_id",
                "base_quality",
                "base_output_tokens",
                "base_latency_ms",
                "base_cuda_time_ms",
                "base_energy_j",
                "base_avg_power_w",
                "base_avg_gpu_utilization",
            ]
        ]
    )

    print(
        slow_base.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # --------------------------------------------------
    # 10. Slowest REASON calls
    # --------------------------------------------------

    print("\n[10] 10 SLOWEST REASON CALLS")

    slow_reason = (
        df.nlargest(
            10,
            "reason_latency_ms",
        )[
            [
                "task_id",
                "reason_quality",
                "reason_output_tokens",
                "reason_latency_ms",
                "reason_cuda_time_ms",
                "reason_energy_j",
                "reason_avg_power_w",
                "reason_avg_gpu_utilization",
            ]
        ]
    )

    print(
        slow_reason.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # --------------------------------------------------
    # 11. Latency/token relationship
    # --------------------------------------------------

    print("\n[11] TOKEN/LATENCY CORRELATION")

    base_corr = df[
        [
            "base_output_tokens",
            "base_latency_ms",
        ]
    ].corr().iloc[0, 1]

    reason_corr = df[
        [
            "reason_output_tokens",
            "reason_latency_ms",
        ]
    ].corr().iloc[0, 1]

    print(
        f"BASE output tokens vs latency:   "
        f"{base_corr:.4f}"
    )

    print(
        f"REASON output tokens vs latency: "
        f"{reason_corr:.4f}"
    )

    # --------------------------------------------------
    # 12. Overall verdict
    # --------------------------------------------------

    critical_failures = (
        df["task_id"].duplicated().sum()
        + delta_mismatches.sum()
        + stop_mismatches.sum()
    )

    print("\n" + "=" * 70)

    if critical_failures == 0:
        print(
            "No critical trace-integrity "
            "errors detected."
        )
    else:
        print(
            f"WARNING: {critical_failures} "
            f"critical integrity errors detected."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()