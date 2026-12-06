import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


TRACES = "data/traces/hotpotqa_100.csv"
SPLITS = "data/splits/hotpotqa_100_split.csv"


UNCERTAINTY_PATTERNS = [
    r"\bi don't know\b",
    r"\bnot sure\b",
    r"\buncertain\b",
    r"\bperhaps\b",
    r"\bpossibly\b",
    r"\bprobably\b",
    r"\bmay be\b",
    r"\bmight be\b",
    r"\bi think\b",
    r"\bi believe\b",
    r"\bcannot determine\b",
    r"\bnot enough information\b",
]


def main():
    df = pd.read_csv(TRACES).merge(
        pd.read_csv(SPLITS),
        on="task_id",
        validate="one_to_one",
    )

    # Keep the held-out test set untouched.
    df = df[df["split"].isin(["train", "val"])].copy()

    answers = df["base_answer"].fillna("").astype(str).str.lower()

    pattern = re.compile("|".join(UNCERTAINTY_PATTERNS))

    df["uncertainty_flag"] = answers.apply(
        lambda text: bool(pattern.search(text))
    )

    df["answer_words"] = answers.str.split().str.len()

    for split in ["train", "val"]:
        subset = df[df["split"] == split]

        print(f"\n{split.upper()} ({len(subset)} tasks)")
        print(
            "Explicit uncertainty:",
            int(subset["uncertainty_flag"].sum()),
        )

        for flag in [False, True]:
            group = subset[subset["uncertainty_flag"] == flag]

            if group.empty:
                continue

            print(
                f"  uncertainty={flag}: "
                f"n={len(group)}, "
                f"mean ΔREASON={group['delta_reason_f1'].mean():+.4f}, "
                f"mean ΔRETRIEVE={group['delta_retrieve_f1'].mean():+.4f}"
            )

        rho, _ = spearmanr(
            subset["answer_words"],
            subset["delta_retrieve_f1"],
        )

        print(f"Answer length vs ΔRETRIEVE Spearman: {rho:+.4f}")


if __name__ == "__main__":
    main()