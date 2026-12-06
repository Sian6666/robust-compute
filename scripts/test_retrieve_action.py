from robustcompute.actions.retrieve import (
    RetrieveAction,
)

from robustcompute.datasets.hotpotqa import (
    HotpotQADataset,
)

from robustcompute.models.llm import (
    LocalLLM,
)

from robustcompute.retrieval.dense_retriever import (
    DenseRetriever,
)


def main():

    dataset = HotpotQADataset(
        split="train"
    )

    task = dataset[0]

    print("Loading LLM...")

    llm = LocalLLM(
        model_name=(
            "Qwen/Qwen2.5-1.5B-Instruct"
        )
    )

    print("Loading retriever...")

    retriever = DenseRetriever()

    action = RetrieveAction(
        llm=llm,
        retriever=retriever,
        top_k=2,
    )

    print("\nExecuting RETRIEVE...")

    result = action.execute(
        task
    )

    print("\n" + "=" * 80)
    print("RETRIEVE ACTION RESULT")
    print("=" * 80)

    print(
        f"Task ID:      {result.task_id}"
    )

    print(
        f"Question:     {task.question}"
    )

    print(
        f"Ground truth: {task.ground_truth}"
    )

    print(
        f"Answer:       {result.answer}"
    )

    print(
        f"Quality:      {result.quality}"
    )

    print("\nModel workload")
    print("----------------")

    print(
        f"Input tokens:  "
        f"{result.input_tokens}"
    )

    print(
        f"Output tokens: "
        f"{result.output_tokens}"
    )

    print(
        f"Total tokens:  "
        f"{result.total_tokens}"
    )

    print("\nGPU telemetry")
    print("----------------")

    print(
        f"Latency:       "
        f"{result.latency_ms:.2f} ms"
    )

    print(
        f"CUDA time:     "
        f"{result.cuda_time_ms:.2f} ms"
    )

    print(
        f"GPU energy:    "
        f"{result.energy_j:.2f} J"
    )

    print(
        f"Peak VRAM:     "
        f"{result.peak_memory_mb:.2f} MB"
    )

    print("\nRetrieval")
    print("----------------")

    print(
        f"Retrieval latency: "
        f"{result.metadata['retrieval_latency_ms']:.2f} ms"
    )

    print(
        "Titles:",
        result.metadata[
            "retrieved_titles"
        ],
    )

    print(
        "Scores:",
        [
            round(score, 4)
            for score in result.metadata[
                "retrieved_scores"
            ]
        ],
    )


if __name__ == "__main__":
    main()