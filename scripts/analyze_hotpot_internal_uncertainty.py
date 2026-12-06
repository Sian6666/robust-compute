
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


TRACES = Path("data/traces/hotpotqa_100.csv")
UNCERTAINTY = Path("data/traces/hotpotqa_80_uncertainty.csv")

FEATURES = [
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

TARGETS = [
    "delta_reason_f1",
    "delta_retrieve_f1",
]


def correlation(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        return float("nan")

    return float(spearmanr(x, y).statistic)


def main():
    traces = pd.read_csv(TRACES)
    uncertainty = pd.read_csv(UNCERTAINTY)

    assert len(uncertainty) == 80
    assert uncertainty["task_id"].is_unique
    assert set(uncertainty["split"]) == {"train", "val"}

    for check in [
        "base_exact_match",
        "base_token_match",
        "base_uncertainty_step_match",
    ]:
        assert uncertainty[check].all(), (
            f"Replay equivalence failed: {check}"
        )

    df = uncertainty.merge(
        traces[["task_id", *TARGETS]],
        on="task_id",
        validate="one_to_one",
    )

    for split in ["train", "val"]:
        subset = df[df["split"] == split]

        print(f"\n{split.upper()} ({len(subset)} tasks)")
        print("=" * 76)

        results = []

        for feature in FEATURES:
            row = {"feature": feature.removeprefix("base_")}

            for target in TARGETS:
                row[target] = correlation(
                    subset[feature],
                    subset[target],
                )

            results.append(row)

        table = pd.DataFrame(results)

        print(
            table.to_string(
                index=False,
                float_format=lambda x: f"{x:+.4f}",
            )
        )

        print("\nStrongest absolute correlations:")

        for target in TARGETS:
            ranked = table.assign(
                magnitude=table[target].abs()
            ).sort_values(
                "magnitude",
                ascending=False,
            )

            print(
                f"  {target}: "
                f"{ranked.iloc[0]['feature']} "
                f"({ranked.iloc[0][target]:+.4f})"
            )


if __name__ == "__main__":
    main()
