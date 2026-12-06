
from pathlib import Path

import numpy as np
import pandas as pd

from robustcompute.models.llm import LocalLLM
from robustcompute.datasets.hotpotqa import HotpotQADataset
from robustcompute.actions.hotpot_base import HotpotBaseInference


TRACE_PATH = Path("data/traces/hotpotqa_100.csv")
SPLIT_PATH = Path("data/splits/hotpotqa_100_split.csv")
OUTPUT_PATH = Path("data/traces/hotpotqa_80_uncertainty.csv")

UNCERTAINTY_KEYS = [
    "mean_token_entropy",
    "max_token_entropy",
    "min_token_entropy",
    "std_token_entropy",
    "mean_logit_margin",
    "min_logit_margin",
    "std_logit_margin",
    "mean_selected_token_probability",
    "min_selected_token_probability",
    "sequence_log_probability",
    "mean_log_probability",
    "perplexity",
    "uncertainty_steps",
]


def normalize(text):
    return " ".join(str(text).split())


def main():
    traces = pd.read_csv(TRACE_PATH)
    splits = pd.read_csv(SPLIT_PATH)

    df = traces.merge(
        splits[["task_id", "split"]],
        on="task_id",
        validate="one_to_one",
    )

    # Preserve the held-out test set.
    df = df[df["split"].isin(["train", "val"])].copy()

    assert len(df) == 80
    assert df["task_id"].nunique() == 80

    dataset = HotpotQADataset(split="train")

    task_map = {
        str(task.task_id): task
        for task in dataset
    }

    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-1.5B-Instruct"
    )

    base = HotpotBaseInference(
        llm=llm,
        max_new_tokens=64,
    )

    rows = []

    for i, (_, trace) in enumerate(df.iterrows(), start=1):
        task_id = str(trace["task_id"])
        task = task_map[task_id]

        if task.question != trace["question"]:
            raise RuntimeError(
                f"Question mismatch: {task_id}"
            )

        result = base.execute(
            task,
            collect_uncertainty=True,
        )

        exact_match = (
            str(result.answer) == str(trace["base_answer"])
        )

        normalized_match = (
            normalize(result.answer)
            == normalize(trace["base_answer"])
        )

        token_match = (
            int(result.output_tokens)
            == int(trace["base_output_tokens"])
        )

        metrics = {}

        for key in UNCERTAINTY_KEYS:
            if key not in result.metadata:
                raise RuntimeError(
                    f"Missing metric {key}: {task_id}"
                )

            value = float(result.metadata[key])

            if not np.isfinite(value):
                raise RuntimeError(
                    f"Nonfinite metric {key}: {task_id}"
                )

            metrics[f"base_{key}"] = value

        step_match = (
            int(result.metadata["uncertainty_steps"])
            == int(result.output_tokens)
        )

        row = {
            "task_id": task_id,
            "split": trace["split"],
            "base_exact_match": exact_match,
            "base_normalized_match": normalized_match,
            "base_token_match": token_match,
            "base_uncertainty_step_match": step_match,
            **metrics,
        }

        rows.append(row)

        print(
            f"[{i:02d}/80] {task_id} "
            f"exact={int(exact_match)} "
            f"tokens={int(token_match)} "
            f"entropy={metrics['base_mean_token_entropy']:.4f}"
        )

        # Checkpoint after every task.
        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        pd.DataFrame(rows).to_csv(
            OUTPUT_PATH,
            index=False,
        )

    output = pd.DataFrame(rows)

    print("\nREPLAY EQUIVALENCE SUMMARY")
    print("=" * 50)

    for column in [
        "base_exact_match",
        "base_normalized_match",
        "base_token_match",
        "base_uncertainty_step_match",
    ]:
        print(
            f"{column}: "
            f"{int(output[column].sum())}/80"
        )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
