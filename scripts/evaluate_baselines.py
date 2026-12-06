import pandas as pd

from robustcompute.evaluation.routing import (
    always_reason,
    always_stop,
    evaluate_routing,
    quality_oracle,
)


TRACE_PATH = (
    "data/traces/"
    "gsm8k_500_split.csv"
)


def main():

    traces = pd.read_csv(
        TRACE_PATH
    )

    policies = {
        "Always STOP":
            always_stop(traces),

        "Always REASON":
            always_reason(traces),

        "Quality Oracle":
            quality_oracle(traces),
    }

    rows = []

    for name, decisions in policies.items():

        metrics = evaluate_routing(
            traces,
            decisions,
        )

        rows.append(
            {
                "policy": name,
                **metrics,
            }
        )

    results = pd.DataFrame(rows)

    display_columns = [
        "policy",
        "quality",
        "reason_rate",
        "mean_total_tokens",
        "mean_total_latency_ms",
        "mean_total_energy_j",
    ]

    print(
        "\nRouting baselines"
    )
    print(
        "-----------------"
    )

    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )


if __name__ == "__main__":
    main()