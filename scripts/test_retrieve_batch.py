import statistics

from robustcompute.actions.retrieve import RetrieveAction
from robustcompute.datasets.hotpotqa import HotpotQADataset
from robustcompute.models.llm import LocalLLM
from robustcompute.retrieval.dense_retriever import DenseRetriever
from robustcompute.evaluation.hotpotqa import (
    supporting_title_recall,
)


NUM_TASKS = 10


def main():

    dataset = HotpotQADataset(
        split="train"
    )

    print("Loading LLM...")
    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-1.5B-Instruct"
    )

    print("Loading retriever...")
    retriever = DenseRetriever()

    action = RetrieveAction(
        llm=llm,
        retriever=retriever,
        top_k=2,
        max_new_tokens=128,
    )

    results = []

    for i in range(NUM_TASKS):

        task = dataset[i]

        print("\n" + "=" * 80)
        print(f"TASK {i + 1}/{NUM_TASKS}")
        print("=" * 80)

        result = action.execute(task)

        support_recall, matched, missed = (
            supporting_title_recall(
                retrieved_titles=result.metadata[
                    "retrieved_titles"
                ],
                supporting_facts=task.metadata[
                    "supporting_facts"
                ],
            )
        )

        retrieval_ms = result.metadata[
            "retrieval_latency_ms"
        ]

        total_ms = result.metadata[
            "total_action_latency_ms"
        ]

        print(f"ID:       {task.task_id}")
        print(f"Question: {task.question}")
        print(f"Truth:    {task.ground_truth}")
        print(f"Answer:   {result.answer}")
        print(f"Quality:  {result.quality:.0f}")

        print(
            "Retrieved:",
            result.metadata["retrieved_titles"],
        )

        print(
            "Scores:   ",
            [
                round(x, 4)
                for x in result.metadata[
                    "retrieved_scores"
                ]
            ],
        )

        print(
            f"Support recall: "
            f"{support_recall:.2f}"
        )

        print(
            f"Matched gold:   {matched}"
        )

        print(
            f"Missed gold:    {missed}"
        )

        print(
            f"Tokens:    "
            f"{result.input_tokens} in / "
            f"{result.output_tokens} out"
        )

        print(
            f"Retrieval: {retrieval_ms:.2f} ms"
        )

        print(
            f"Generation:{result.latency_ms:.2f} ms"
        )

        print(
            f"Total:     {total_ms:.2f} ms"
        )

        print(
            f"GPU energy:{result.energy_j:.2f} J"
        )

        results.append(
            {
                "quality": result.quality,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "retrieval_ms": retrieval_ms,
                "generation_ms": result.latency_ms,
                "total_ms": total_ms,
                "energy_j": result.energy_j,
                "support_recall": support_recall,
            }
        )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    accuracy = statistics.mean(
        x["quality"]
        for x in results
    )

    print("\n" + "=" * 80)
    print("10-TASK RETRIEVE PILOT SUMMARY")
    print("=" * 80)

    print(
        f"Accuracy:               "
        f"{accuracy:.3f} "
        f"({sum(x['quality'] for x in results):.0f}/"
        f"{NUM_TASKS})"
    )

    print(
        f"Mean input tokens:      "
        f"{statistics.mean(x['input_tokens'] for x in results):.2f}"
    )

    print(
        f"Mean output tokens:     "
        f"{statistics.mean(x['output_tokens'] for x in results):.2f}"
    )

    print(
        f"Mean retrieval latency: "
        f"{statistics.mean(x['retrieval_ms'] for x in results):.2f} ms"
    )

    print(
        f"Mean generation latency:"
        f" {statistics.mean(x['generation_ms'] for x in results):.2f} ms"
    )

    print(
        f"Mean total latency:     "
        f"{statistics.mean(x['total_ms'] for x in results):.2f} ms"
    )

    print(
        f"Mean generation GPU "
        f"energy: {statistics.mean(x['energy_j'] for x in results):.2f} J"
    )

    print(
        f"Mean support recall:     "
        f"{statistics.mean(x['support_recall'] for x in results):.3f}"
    )


if __name__ == "__main__":
    main()