from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedPassage:
    rank: int
    title: str
    text: str
    score: float
    context_index: int


class DenseRetriever:
    """
    Dense retriever over the candidate context supplied with a task.

    The retriever has NO access to ground truth or supporting-fact
    annotations.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model_name = model_name

        self.encoder = SentenceTransformer(
            model_name
        )

    def _prepare_passages(
        self,
        context: dict,
    ) -> list[dict]:

        titles = context["title"]
        sentence_groups = context["sentences"]

        if len(titles) != len(sentence_groups):
            raise ValueError(
                "HotpotQA context titles and sentence groups "
                "have different lengths."
            )

        passages = []

        for idx, (title, sentences) in enumerate(
            zip(titles, sentence_groups)
        ):
            # Keep a HotpotQA paragraph together rather than
            # independently retrieving individual sentences.
            body = " ".join(
                sentence.strip()
                for sentence in sentences
                if sentence.strip()
            )

            text = f"{title}. {body}".strip()

            passages.append(
                {
                    "title": title,
                    "text": text,
                    "context_index": idx,
                }
            )

        return passages

    def retrieve(
        self,
        question: str,
        context: dict,
        top_k: int = 2,
    ) -> list[RetrievedPassage]:

        passages = self._prepare_passages(
            context
        )

        if not passages:
            return []

        top_k = min(
            top_k,
            len(passages),
        )

        passage_texts = [
            passage["text"]
            for passage in passages
        ]

        # Normalization allows inner product to represent
        # cosine similarity.
        passage_embeddings = self.encoder.encode(
            passage_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        question_embedding = self.encoder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dimension = passage_embeddings.shape[1]

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(
            passage_embeddings
        )

        scores, indices = index.search(
            question_embedding,
            top_k,
        )

        results = []

        for rank, (
            context_index,
            score,
        ) in enumerate(
            zip(indices[0], scores[0]),
            start=1,
        ):

            passage = passages[
                int(context_index)
            ]

            results.append(
                RetrievedPassage(
                    rank=rank,
                    title=passage["title"],
                    text=passage["text"],
                    score=float(score),
                    context_index=passage[
                        "context_index"
                    ],
                )
            )

        return results