from pathlib import Path
import time

import pandas as pd

from robustcompute.models.llm import LocalLLM
from robustcompute.datasets.gsm8k import GSM8KDataset
from robustcompute.actions.base_inference import BaseInference
from robustcompute.evaluation.gsm8k import extract_numeric_answer


TRACE_PATH = Path(
    "data/traces/gsm8k_500_split.csv"
)

CHECKPOINT_PATH = Path(
    "data/traces/"
    "gsm8k_500_uncertainty_checkpoint.csv"
)

OUTPUT_PATH = Path(
    "data/traces/gsm8k_500_uncertainty.csv"
)


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 96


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


def normalize_text(text: str) -> str:
    """
    Normalize insignificant whitespace differences
    without altering actual generated content.
    """
    return " ".join(str(text).split())


def save_checkpoint(rows):
    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).to_csv(
        CHECKPOINT_PATH,
        index=False,
    )


def main():

    # ==========================================
    # LOAD FROZEN TRACE
    # ==========================================

    traces = pd.read_csv(TRACE_PATH)

    print(
        f"Loaded {len(traces)} frozen traces."
    )

    assert len(traces) == 500
    assert traces["task_id"].nunique() == 500

    # ==========================================
    # LOAD DATASET
    # ==========================================

    dataset = GSM8KDataset(
        split="train"
    )

    task_map = {
        str(task.task_id): task
        for task in dataset
    }

    print(
        f"Loaded {len(task_map)} GSM8K tasks."
    )

    # Verify every frozen task can be recovered.
    missing = [
        str(task_id)
        for task_id in traces["task_id"]
        if str(task_id) not in task_map
    ]

    if missing:
        raise RuntimeError(
            "Could not recover frozen task IDs: "
            f"{missing[:10]}"
        )

    # ==========================================
    # MODEL
    # ==========================================

    llm = LocalLLM(
        model_name=MODEL_NAME,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    base = BaseInference(
        llm=llm,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    # ==========================================
    # RESUME CHECKPOINT
    # ==========================================

    completed_rows = []

    if CHECKPOINT_PATH.exists():

        checkpoint = pd.read_csv(
            CHECKPOINT_PATH
        )

        completed_rows = (
            checkpoint.to_dict("records")
        )

        completed_ids = set(
            checkpoint["task_id"]
            .astype(str)
            .tolist()
        )

        print(
            f"Resuming from checkpoint: "
            f"{len(completed_ids)} completed."
        )

    else:
        completed_ids = set()

        print(
            "No checkpoint found. "
            "Starting from task 0."
        )

    # ==========================================
    # AUGMENTATION
    # ==========================================

    start_time = time.perf_counter()

    for position, trace in traces.iterrows():

        task_id = str(trace["task_id"])

        if task_id in completed_ids:
            continue

        task = task_map[task_id]

        # Strong dataset consistency check.
        if str(task.question) != str(
            trace["question"]
        ):
            raise RuntimeError(
                f"Question mismatch for "
                f"{task_id}"
            )

        # --------------------------------------
        # BASE replay
        # --------------------------------------

        result = base.execute(
            task,
            collect_uncertainty=True,
        )

        # --------------------------------------
        # EQUIVALENCE CHECKS
        # --------------------------------------

        frozen_answer = str(
            trace["base_answer"]
        )

        replay_answer = str(
            result.answer
        )

        exact_text_match = (
            replay_answer == frozen_answer
        )

        normalized_text_match = (
            normalize_text(replay_answer)
            ==
            normalize_text(frozen_answer)
        )

        frozen_numeric = (
            extract_numeric_answer(
                frozen_answer
            )
        )

        replay_numeric = (
            extract_numeric_answer(
                replay_answer
            )
        )

        numeric_answer_match = (
            frozen_numeric
            == replay_numeric
        )

        quality_match = (
            float(result.quality)
            ==
            float(trace["base_quality"])
        )

        token_count_match = (
            int(result.output_tokens)
            ==
            int(trace["base_output_tokens"])
        )

        uncertainty_step_match = (
            int(
                result.metadata[
                    "uncertainty_steps"
                ]
            )
            ==
            int(result.output_tokens)
        )

        # --------------------------------------
        # OUTPUT ROW
        # --------------------------------------

        row = trace.to_dict()

        row.update({
            "replay_base_answer":
                replay_answer,

            "replay_base_quality":
                result.quality,

            "replay_base_output_tokens":
                result.output_tokens,

            "base_exact_text_match":
                exact_text_match,

            "base_normalized_text_match":
                normalized_text_match,

            "base_numeric_answer_match":
                numeric_answer_match,

            "base_quality_match":
                quality_match,

            "base_token_count_match":
                token_count_match,

            "uncertainty_step_match":
                uncertainty_step_match,
        })

        for key in UNCERTAINTY_KEYS:

            if key not in result.metadata:
                raise RuntimeError(
                    f"Missing uncertainty metric "
                    f"{key} for {task_id}"
                )

            row[
                f"base_{key}"
            ] = result.metadata[key]

        completed_rows.append(row)
        completed_ids.add(task_id)

        # --------------------------------------
        # PROGRESS
        # --------------------------------------

        completed = len(completed_ids)

        elapsed = (
            time.perf_counter()
            - start_time
        )

        print(
            f"[{completed:03d}/500] "
            f"{task_id} | "
            f"Q={result.quality:.0f} | "
            f"tok={result.output_tokens:3d} | "
            f"text={int(normalized_text_match)} | "
            f"num={int(numeric_answer_match)} | "
            f"entropy="
            f"{result.metadata['mean_token_entropy']:.3f}"
        )

        # Save every task.
        #
        # 500 rows is tiny, so reliability is
        # more important than minimizing writes.
        save_checkpoint(
            completed_rows
        )

    # ==========================================
    # FINAL DATASET
    # ==========================================

    augmented = pd.DataFrame(
        completed_rows
    )

    # Restore canonical frozen-trace ordering.
    order = {
        str(task_id): i
        for i, task_id
        in enumerate(
            traces["task_id"].astype(str)
        )
    }

    augmented["_order"] = (
        augmented["task_id"]
        .astype(str)
        .map(order)
    )

    augmented = (
        augmented
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    assert len(augmented) == 500
    assert augmented["task_id"].nunique() == 500

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    augmented.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ==========================================
    # REPORT
    # ==========================================

    print("\n" + "=" * 60)
    print("BASE REPLAY EQUIVALENCE")
    print("=" * 60)

    checks = [
        "base_exact_text_match",
        "base_normalized_text_match",
        "base_numeric_answer_match",
        "base_quality_match",
        "base_token_count_match",
        "uncertainty_step_match",
    ]

    for column in checks:

        matches = int(
            augmented[column].sum()
        )

        print(
            f"{column:<30} "
            f"{matches}/500 "
            f"({matches / 500:.1%})"
        )

    print("\nUncertainty summary")
    print("-------------------")

    summary_columns = [
        "base_mean_token_entropy",
        "base_mean_logit_margin",
        "base_mean_selected_token_probability",
        "base_mean_log_probability",
        "base_perplexity",
    ]

    print(
        augmented[
            summary_columns
        ].describe().round(4)
    )

    print(
        "\nSaved augmented dataset to:"
    )

    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()