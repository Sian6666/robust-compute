from robustcompute.actions.hotpot_base import (
    HotpotBaseInference,
)
from robustcompute.actions.hotpot_reason import (
    HotpotReasonAction,
)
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

    base = HotpotBaseInference(
        llm=llm,
    )

    reason = HotpotReasonAction(
        llm=llm,
    )

    retrieve = RetrieveAction(
        llm=llm,
        retriever=retriever,
        top_k=2,
        max_new_tokens=64,
    )

    rows = []

    for i in range(NUM_TASKS):

        task = dataset[i]

        print("\n" + "=" * 80)
        print(f"TASK {i + 1}/{NUM_TASKS}")
        print("=" * 80)

        base_result = base.execute(task)
        reason_result = reason.execute(task)
        retrieve_result = retrieve.execute(task)

        delta_reason = (
            reason_result.quality
            - base_result.quality
        )

        delta_retrieve = (
            retrieve_result.quality
            - base_result.quality
        )

        print(f"Question: {task.question}")
        print(f"Truth:    {task.ground_truth}")

        print("\nBASE")
        print(
            f"  Answer:  {base_result.answer}"
        )
        print(
            f"  Quality: {base_result.quality:.0f}"
        )
        print(
            f"  Tokens:  {base_result.output_tokens}"
        )
        print(
            f"  Energy:  {base_result.energy_j:.2f} J"
        )

        print("\nREASON")
        print(
            f"  Answer:  {reason_result.answer}"
        )
        print(
            f"  Quality: {reason_result.quality:.0f}"
        )
        print(
            f"  ΔQ:      {delta_reason:+.0f}"
        )
        print(
            f"  Tokens:  {reason_result.output_tokens}"
        )
        print(
            f"  Energy:  {reason_result.energy_j:.2f} J"
        )

        print("\nRETRIEVE")
        print(
            f"  Answer:  {retrieve_result.answer}"
        )
        print(
            f"  Quality: {retrieve_result.quality:.0f}"
        )
        print(
            f"  ΔQ:      {delta_retrieve:+.0f}"
        )
        print(
            f"  Tokens:  {retrieve_result.output_tokens}"
        )
        print(
            f"  Energy:  {retrieve_result.energy_j:.2f} J"
        )
        print(
            f"  Retrieval latency: "
            f"{retrieve_result.metadata['retrieval_latency_ms']:.2f} ms"
        )

        rows.append(
            {
                "base": base_result.quality,
                "reason": reason_result.quality,
                "retrieve": retrieve_result.quality,
                "delta_reason": delta_reason,
                "delta_retrieve": delta_retrieve,
                "base_energy": base_result.energy_j,
                "reason_energy": reason_result.energy_j,
                "retrieve_energy":
                    retrieve_result.energy_j,
            }
        )

    print("\n" + "=" * 80)
    print("HETEROGENEOUS ACTION PILOT")
    print("=" * 80)

    for action in [
        "base",
        "reason",
        "retrieve",
    ]:
        accuracy = sum(
            row[action]
            for row in rows
        ) / len(rows)

        print(
            f"{action.upper():10s} accuracy: "
            f"{accuracy:.3f}"
        )

    reason_help = sum(
        row["delta_reason"] > 0
        for row in rows
    )

    retrieve_help = sum(
        row["delta_retrieve"] > 0
        for row in rows
    )

    print(
        f"\nREASON improves BASE:   "
        f"{reason_help}/{NUM_TASKS}"
    )

    print(
        f"RETRIEVE improves BASE: "
        f"{retrieve_help}/{NUM_TASKS}"
    )

    # Action uniquely succeeds where the other
    # intervention fails.
    reason_only = sum(
        row["reason"] > row["base"]
        and row["retrieve"] <= row["base"]
        for row in rows
    )

    retrieve_only = sum(
        row["retrieve"] > row["base"]
        and row["reason"] <= row["base"]
        for row in rows
    )

    print(
        f"REASON-only improvements:   "
        f"{reason_only}"
    )

    print(
        f"RETRIEVE-only improvements: "
        f"{retrieve_only}"
    )


if __name__ == "__main__":
    main()