from robustcompute.core.task import Task
from robustcompute.evaluation.hotpotqa import (
    score_hotpotqa,
)


class HotpotReasonAction:
    """
    Deliberate closed-book reasoning for HotpotQA.

    No retrieval context is supplied.
    """

    def __init__(
        self,
        llm,
        max_new_tokens: int = 256,
    ):
        self.llm = llm
        self.max_new_tokens = max_new_tokens

    def execute(
        self,
        task: Task,
    ):

        if task.dataset != "hotpotqa":
            raise ValueError(
                "HotpotReasonAction currently supports "
                "HotpotQA only."
            )

        prompt = f"""
Answer the following question using your existing knowledge.

Question:
{task.question}

Reason through the question step by step.
Resolve any comparisons or intermediate relationships carefully.

At the end, output:
FINAL_ANSWER: <answer>
""".strip()

        result = self.llm.generate(
            prompt=prompt,
            task_id=task.task_id,
            action="REASON",
            max_new_tokens=self.max_new_tokens,
        )

        result.quality = score_hotpotqa(
            result.answer,
            task.ground_truth,
        )

        return result