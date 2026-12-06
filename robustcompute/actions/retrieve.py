import time

from robustcompute.core.task import Task
from robustcompute.core.result import ActionResult
from robustcompute.evaluation.hotpotqa import (
    score_hotpotqa,
)
from robustcompute.retrieval.dense_retriever import (
    DenseRetriever,
)


class RetrieveAction:

    def __init__(
        self,
        llm,
        retriever: DenseRetriever,
        top_k: int = 2,
        max_new_tokens: int = 64,
    ):
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens

    def execute(
        self,
        task: Task,
    ) -> ActionResult:

        if task.dataset != "hotpotqa":
            raise ValueError(
                "RetrieveAction currently supports "
                "HotpotQA only."
            )

        context = task.metadata[
            "context"
        ]

        # ------------------------------------------
        # RETRIEVAL
        # ------------------------------------------

        retrieval_start = time.perf_counter()

        retrieved = self.retriever.retrieve(
            question=task.question,
            context=context,
            top_k=self.top_k,
        )

        retrieval_latency_ms = (
            time.perf_counter()
            - retrieval_start
        ) * 1000.0


        # ------------------------------------------
        # BUILD CONTEXT
        # ------------------------------------------

        retrieved_context = "\n\n".join(
            (
                f"[{result.rank}] "
                f"{result.text}"
            )
            for result in retrieved
        )

        prompt = f"""
Answer the question using only the retrieved context.

Question:
{task.question}

Retrieved context:
{retrieved_context}

Use the evidence to determine the answer.
Do any necessary comparison or reasoning internally.

Your entire response must be exactly one line:
FINAL_ANSWER: <answer>

Do not include explanations, reasoning, or any other text.
""".strip()

        # ------------------------------------------
        # LLM INFERENCE
        # ------------------------------------------

        result = self.llm.generate(
            prompt=prompt,
            task_id=task.task_id,
            action="RETRIEVE",
            max_new_tokens=self.max_new_tokens,
        )

        result.quality = score_hotpotqa(
            result.answer,
            task.ground_truth,
        )

        generation_latency_ms = result.latency_ms

        total_action_latency_ms = (
            retrieval_latency_ms
            + generation_latency_ms
        )

        # ------------------------------------------
        # RETRIEVAL METADATA
        # ------------------------------------------

        result.metadata.update(
            {
                "retrieval_top_k":
                    self.top_k,

                "retrieval_latency_ms":
                    retrieval_latency_ms,

                "generation_latency_ms":
                    generation_latency_ms,

                "total_action_latency_ms":
                    total_action_latency_ms,

                "retrieved_titles": [
                    item.title
                    for item in retrieved
                ],

                "retrieved_scores": [
                    item.score
                    for item in retrieved
                ],

                "retrieved_context_indices": [
                    item.context_index
                    for item in retrieved
                ],
            }
        )

        return result