from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


TRACE_PATH = Path(
    "data/traces/gsm8k_500_uncertainty.csv"
)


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


def main():

    df = pd.read_csv(TRACE_PATH)

    assert len(df) == 500

    # Same target used by the utility estimator.
    df["reason_helpful"] = (
        df["delta_reason"] > 0
    ).astype(int)

    positive = df[
        df["reason_helpful"] == 1
    ]

    negative = df[
        df["reason_helpful"] == 0
    ]

    print("=" * 72)
    print("UNCERTAINTY SIGNAL ANALYSIS")
    print("=" * 72)

    print(f"\nSamples:       {len(df)}")
    print(f"REASON helps:  {len(positive)}")
    print(f"No improvement:{len(negative)}")

    results = []

    for feature in FEATURES:

        values = df[feature].to_numpy(
            dtype=float
        )

        labels = df[
            "reason_helpful"
        ].to_numpy()

        auc = roc_auc_score(
            labels,
            values,
        )

        # Direction-independent discrimination.
        #
        # Example:
        # AUC 0.30 means LOW values predict
        # REASON-helpful cases. Its discrimination
        # strength is therefore equivalent to 0.70.
        directional_auc = auc

        discrimination_auc = max(
            auc,
            1.0 - auc,
        )

        positive_mean = positive[
            feature
        ].mean()

        negative_mean = negative[
            feature
        ].mean()

        positive_median = positive[
            feature
        ].median()

        negative_median = negative[
            feature
        ].median()

        pooled_std = np.sqrt(
            (
                positive[feature].var()
                +
                negative[feature].var()
            )
            / 2.0
        )

        if pooled_std > 0:
            standardized_difference = (
                positive_mean
                - negative_mean
            ) / pooled_std
        else:
            standardized_difference = 0.0

        results.append({
            "feature": feature,
            "helpful_mean": positive_mean,
            "nonhelpful_mean": negative_mean,
            "helpful_median": positive_median,
            "nonhelpful_median": negative_median,
            "auc": directional_auc,
            "discrimination_auc":
                discrimination_auc,
            "std_difference":
                standardized_difference,
        })

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "discrimination_auc",
        ascending=False,
    )

    pd.set_option(
        "display.max_columns",
        None,
    )

    pd.set_option(
        "display.width",
        200,
    )

    print("\n" + "=" * 72)
    print("FEATURE RANKING")
    print("=" * 72)

    print(
        results_df[
            [
                "feature",
                "helpful_mean",
                "nonhelpful_mean",
                "auc",
                "discrimination_auc",
                "std_difference",
            ]
        ].round(4).to_string(
            index=False
        )
    )

    print("\nInterpretation")
    print("--------------")

    best = results_df.iloc[0]

    print(
        f"Strongest individual signal: "
        f"{best['feature']}"
    )

    print(
        f"Directional AUC: "
        f"{best['auc']:.4f}"
    )

    print(
        f"Direction-independent AUC: "
        f"{best['discrimination_auc']:.4f}"
    )

    print(
        f"Standardized mean difference: "
        f"{best['std_difference']:.4f}"
    )


if __name__ == "__main__":
    main()