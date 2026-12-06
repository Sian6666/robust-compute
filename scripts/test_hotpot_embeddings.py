import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


TRACES = "data/traces/hotpotqa_100.csv"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    df = pd.read_csv(TRACES)

    model = SentenceTransformer(MODEL)

    questions = df["question"].fillna("").astype(str).tolist()
    answers = df["base_answer"].fillna("").astype(str).tolist()

    question_embeddings = model.encode(
        questions,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    answer_embeddings = model.encode(
        answers,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    similarities = np.sum(
        question_embeddings * answer_embeddings,
        axis=1,
    )

    print("Question embeddings:", question_embeddings.shape)
    print("BASE answer embeddings:", answer_embeddings.shape)

    print("\nQuestion-answer cosine similarity:")
    print(f"Minimum: {similarities.min():.4f}")
    print(f"Mean:    {similarities.mean():.4f}")
    print(f"Maximum: {similarities.max():.4f}")

    np.savez_compressed(
        "data/traces/hotpotqa_100_embeddings.npz",
        task_ids=df["task_id"].to_numpy(dtype=str),
        question_embeddings=question_embeddings,
        answer_embeddings=answer_embeddings,
        qa_similarity=similarities,
    )

    print("\nEmbeddings saved successfully.")


if __name__ == "__main__":
    main()