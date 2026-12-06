
import pandas as pd

from robustcompute.models.llm import LocalLLM
from robustcompute.datasets.hotpotqa import HotpotQADataset
from robustcompute.actions.hotpot_base import HotpotBaseInference


TRACE_PATH = "data/traces/hotpotqa_100.csv"
SPLIT_PATH = "data/splits/hotpotqa_100_split.csv"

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

    # No test-set inspection during development.
    df = df[df["split"] == "train"].head(5)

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

    print("\nHOTPOTQA BASE REPLAY TEST")
    print("=" * 65)

    for _, row in df.iterrows():
        task_id = str(row["task_id"])
        task = task_map[task_id]

        assert task.question == row["question"], (
            f"Question mismatch for {task_id}"
        )

        result = base.execute(
            task,
            collect_uncertainty=True,
        )

        frozen = str(row["base_answer"])
        replay = str(result.answer)

        exact_match = frozen == replay
        normalized_match = normalize(frozen) == normalize(replay)

        print(f"\nTask: {task_id}")
        print(f"Exact answer match:      {exact_match}")
        print(f"Normalized answer match: {normalized_match}")
        print(f"Frozen output tokens:    {row['base_output_tokens']}")
        print(f"Replay output tokens:    {result.output_tokens}")

        if not normalized_match:
            print(f"Frozen: {frozen[:200]!r}")
            print(f"Replay: {replay[:200]!r}")

        uncertainty = result.metadata

        for key in UNCERTAINTY_KEYS:
            if key not in uncertainty:
                raise RuntimeError(
                    f"Missing uncertainty metric: {key}"
                )

            print(f"  {key}: {uncertainty[key]}")

        assert (
            int(uncertainty["uncertainty_steps"])
            == int(result.output_tokens)
        ), "Uncertainty step count does not match output tokens"


if __name__ == "__main__":
    main()
