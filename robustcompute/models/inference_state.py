from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class InferenceState:
    """
    Reusable Transformer inference state produced by a shared prefill.

    The state represents an already-processed token prefix. Candidate
    inference actions can branch from this state without recomputing
    the prefix.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    past_key_values: Any

    prompt_text: str
    input_tokens: int

    prefill_latency_ms: float = 0.0
    prefill_cuda_time_ms: float = 0.0

    @property
    def sequence_length(self) -> int:
        return self.input_ids.shape[-1]