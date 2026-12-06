from robustcompute.datasets.hotpotqa import (
    HotpotQADataset,
)

from robustcompute.retrieval.dense_retriever import (
    DenseRetriever,
)


def main():

    dataset = HotpotQADataset(
        split="train"
    )

    task = dataset[0]

    retriever = DenseRetriever()

    results = retriever.retrieve(
        question=task.question,
        context=task.metadata["context"],
        top_k=2,
    )

    print("=" * 80)
    print("QUESTION")
    print("=" * 80)

    print(task.question)

    print("\nGround truth:")
    print(task.ground_truth)

    print("\n" + "=" * 80)
    print("RETRIEVED PASSAGES")
    print("=" * 80)

    for result in results:

        print(
            f"\nRank: {result.rank}"
        )

        print(
            f"Title: {result.title}"
        )

        print(
            f"Similarity: "
            f"{result.score:.4f}"
        )

        print(
            f"Context index: "
            f"{result.context_index}"
        )

        print("\nText:")
        print(result.text)

        print("-" * 80)


if __name__ == "__main__":
    main()