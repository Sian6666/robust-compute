import re

import numpy as np
from sentence_transformers import SentenceTransformer

from robustcompute.core.task import Task
from robustcompute.core.result import ActionResult


class StateBuilder:
    """
    Builds the observable state available to RobustCompute
    after BASE inference and before an escalation action is chosen.

    IMPORTANT:
    This state must contain only information available at routing time.
    It must never contain ground-truth quality, REASON outputs,
    delta_reason, or any other counterfactual information.
    """

    FEATURE_NAMES = [
        # -----------------------------
        # Task / prompt features
        # -----------------------------
        "question_char_count",
        "question_word_count",
        "question_number_count",

        "has_percentage",
        "has_currency",
        "has_duration",
        "has_calendar_reference",
        "has_rate",
        "has_fraction",
        "has_comparison",

        # -----------------------------
        # BASE generation features
        # -----------------------------
        "base_input_tokens",
        "base_output_tokens",
        "base_decoding_steps",
        "base_hit_token_limit",

        # -----------------------------
        # BASE answer features
        # -----------------------------
        "base_answer_char_count",
        "base_answer_word_count",
        "base_has_numeric_answer",

        # -----------------------------
        # Runtime / resource features
        # -----------------------------
        "base_latency_ms",
        "base_cuda_time_ms",
        "base_peak_extra_memory_mb",
        "base_avg_power_w",
        "base_energy_j",
        "base_avg_gpu_utilization",
        "base_avg_memory_utilization",
    ]

    def __init__(
        self,
        base_max_new_tokens: int = 96,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.base_max_new_tokens = base_max_new_tokens
        self.embedding_model_name = (
            embedding_model_name
        )

        self.embedding_model = SentenceTransformer(
            embedding_model_name
        )

    def _build_structured_features(
        self,
        question: str,
        base_answer: str,
        base_input_tokens: float,
        base_output_tokens: float,
        base_decoding_steps: float,
        base_latency_ms: float,
        base_cuda_time_ms: float,
        base_peak_extra_memory_mb: float,
        base_avg_power_w: float,
        base_energy_j: float,
        base_avg_gpu_utilization: float,
        base_avg_memory_utilization: float,
    ) -> np.ndarray:

        question_lower = question.lower()

        question_char_count = len(question)
        question_word_count = len(question.split())

        question_number_count = len(
            re.findall(
                r"-?\d+(?:,\d{3})*(?:\.\d+)?",
                question,
            )
        )

        has_percentage = self._contains_any(
            question_lower,
            ["%", "percent", "percentage"],
        )

        has_currency = self._contains_any(
            question_lower,
            [
                "$",
                "dollar",
                "dollars",
                "cent",
                "cents",
                "cost",
                "price",
            ],
        )

        has_duration = self._contains_any(
            question_lower,
            [
                "second", "seconds",
                "minute", "minutes",
                "hour", "hours",
                "day", "days",
                "week", "weeks",
                "month", "months",
                "year", "years",
            ],
        )

        has_calendar_reference = self._contains_any(
            question_lower,
            [
                "january", "february", "march",
                "april", "may", "june",
                "july", "august", "september",
                "october", "november", "december",
                "monday", "tuesday", "wednesday",
                "thursday", "friday",
                "saturday", "sunday",
                "yesterday", "today", "tomorrow",
            ],
        )

        has_rate = self._contains_any(
            question_lower,
            ["per ", "each", "every", "rate"],
        )

        has_fraction = self._contains_any(
            question_lower,
            ["half", "third", "quarter", "fraction"],
        )

        has_comparison = self._contains_any(
            question_lower,
            [
                "more than",
                "less than",
                "fewer than",
                "twice",
                "double",
                "triple",
                "times as",
            ],
        )

        return np.array(
            [
                len(question),
                len(question.split()),
                question_number_count,

                has_percentage,
                has_currency,
                has_duration,
                has_calendar_reference,
                has_rate,
                has_fraction,
                has_comparison,

                base_input_tokens,
                base_output_tokens,
                base_decoding_steps,

                int(
                    base_output_tokens
                    >= self.base_max_new_tokens
                ),

                len(base_answer),
                len(base_answer.split()),

                int(
                    bool(
                        re.search(
                            r"-?\d+(?:,\d{3})*(?:\.\d+)?",
                            base_answer,
                        )
                    )
                ),

                base_latency_ms,
                base_cuda_time_ms,
                base_peak_extra_memory_mb,
                base_avg_power_w,
                base_energy_j,
                base_avg_gpu_utilization,
                base_avg_memory_utilization,
            ],
            dtype=np.float32,
        )

    def build_structured(
        self,
        task: Task,
        base_result: ActionResult,
    ) -> np.ndarray:

        return self._build_structured_features(
            question=task.question,
            base_answer=base_result.answer,
            base_input_tokens=base_result.input_tokens,
            base_output_tokens=base_result.output_tokens,
            base_decoding_steps=base_result.decoding_steps,
            base_latency_ms=base_result.latency_ms,
            base_cuda_time_ms=base_result.cuda_time_ms,
            base_peak_extra_memory_mb=base_result.peak_extra_memory_mb,
            base_avg_power_w=base_result.avg_power_w,
            base_energy_j=base_result.energy_j,
            base_avg_gpu_utilization=base_result.avg_gpu_utilization,
            base_avg_memory_utilization=base_result.avg_memory_utilization,
        )

    def build_structured_from_trace(
        self,
        row,
    ) -> np.ndarray:

        return self._build_structured_features(
            question=str(row["question"]),
            base_answer=str(row["base_answer"]),
            base_input_tokens=float(row["base_input_tokens"]),
            base_output_tokens=float(row["base_output_tokens"]),
            base_decoding_steps=float(row["base_decoding_steps"]),
            base_latency_ms=float(row["base_latency_ms"]),
            base_cuda_time_ms=float(row["base_cuda_time_ms"]),
            base_peak_extra_memory_mb=float(
                row["base_peak_extra_memory_mb"]
            ),
            base_avg_power_w=float(
                row["base_avg_power_w"]
            ),
            base_energy_j=float(
                row["base_energy_j"]
            ),
            base_avg_gpu_utilization=float(
                row["base_avg_gpu_utilization"]
            ),
            base_avg_memory_utilization=float(
                row["base_avg_memory_utilization"]
            ),
        )

    def build_from_trace(
        self,
        row,
    ) -> np.ndarray:

        question = str(row["question"])

        embedding = self.embedding_model.encode(
            question,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        structured = (
            self.build_structured_from_trace(row)
        )

        return np.concatenate(
            [
                embedding,
                structured,
            ]
        ).astype(np.float32)


    def build_embedding(
        self,
        task: Task,
    ) -> np.ndarray:
        """
        Build the semantic representation of the
        original task question.

        Only the question is embedded because it is
        available before the routing decision.
        """

        embedding = self.embedding_model.encode(
            task.question,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.astype(
            np.float32
        )

    def build(
        self,
        task: Task,
        base_result: ActionResult,
    ) -> np.ndarray:
        """
        Build the complete routing state:

            x = [semantic embedding ; structured state]
        """

        embedding = self.build_embedding(
            task
        )

        structured = self.build_structured(
            task,
            base_result,
        )

        return np.concatenate(
            [
                embedding,
                structured,
            ]
        ).astype(np.float32)

    def feature_names(self) -> list[str]:
        return list(self.FEATURE_NAMES)

    @staticmethod
    def _contains_any(
        text: str,
        terms: list[str],
    ) -> int:
        return int(
            any(
                term in text
                for term in terms
            )
        )