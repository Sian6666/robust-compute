from robustcompute.core.task import Task
from robustcompute.evaluation.hotpotqa import (
    score_hotpotqa,
)


class HotpotBaseInference:
    """
    Lightweight closed-book BASE inference for HotpotQA.

    No retrieval context is supplied.
    """

    def __init__(
        self,
        llm,
        max_new_tokens: int = 64,
    ):
        self.llm = llm
        self.max_new_tokens = max_new_tokens

    def execute(
        self,
        task: Task,
        collect_uncertainty: bool = False,
    ):

        if task.dataset != "hotpotqa":
            raise ValueError(
                "HotpotBaseInference currently supports "
                "HotpotQA only."
            )

        prompt = f"""
Answer the following question using your existing knowledge.

Question:
{task.question}

Do not use external context.
Do any necessary reasoning internally.

Your entire response must be exactly one line:
FINAL_ANSWER: <answer>

Do not include explanations, reasoning, or any other text.
""".strip()

        result = self.llm.generate(
            prompt=prompt,
            task_id=task.task_id,
            action="BASE",
            max_new_tokens=self.max_new_tokens,
            collect_uncertainty=collect_uncertainty,
        )

        result.quality = score_hotpotqa(
            result.answer,
            task.ground_truth,
        )

        return result