import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from robustcompute.core.result import ActionResult
from robustcompute.telemetry.gpu import GPUMonitor
from robustcompute.models.inference_state import InferenceState

class LocalLLM:

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 256,
        device: str | None = None,
    ):

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        if device is None:
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = device

        print(
            f"Loading model: {self.model_name}"
        )

        print(
            f"Using device: {self.device}"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                self.model_name
            )
        )

        dtype = (
            torch.float16
            if self.device == "cuda"
            else torch.float32
        )

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=dtype,
            )
        )

        self.model.to(
            self.device
        )

        self.model.eval()

        self.gpu_monitor = None

        if self.device == "cuda":
            self.gpu_monitor = GPUMonitor(
                device_index=0,
                sampling_interval_s=0.05,
            )


    def prefill(
        self,
        prompt: str,
    ) -> InferenceState:

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        ).to(self.device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        if self.device == "cuda":
            torch.cuda.synchronize()

            cuda_start = torch.cuda.Event(
                enable_timing=True
            )

            cuda_end = torch.cuda.Event(
                enable_timing=True
            )

            cuda_start.record()

        wall_start = time.perf_counter()

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )

        if self.device == "cuda":
            cuda_end.record()
            torch.cuda.synchronize()

        wall_end = time.perf_counter()

        prefill_latency_ms = (
            wall_end - wall_start
        ) * 1000.0

        prefill_cuda_time_ms = 0.0

        if self.device == "cuda":
            prefill_cuda_time_ms = (
                cuda_start.elapsed_time(cuda_end)
            )

        return InferenceState(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=outputs.past_key_values,
            prompt_text=prompt,
            input_tokens=input_ids.shape[-1],
            prefill_latency_ms=prefill_latency_ms,
            prefill_cuda_time_ms=prefill_cuda_time_ms,
        )

    def generate_from_state(
            self,
            state: InferenceState,
            continuation: str,
            max_new_tokens: int = 64,
        ) -> str:
            """
            Continue generation from a reusable prefilled KV-cache state.

            The cached prefix is not recomputed. Only the continuation tokens
            and subsequently generated tokens are processed.
            """

            # ---------------------------------------------------------
            # 1. Tokenize ONLY the new continuation
            # ---------------------------------------------------------

            continuation_inputs = self.tokenizer(
                continuation,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(self.device)

            continuation_ids = continuation_inputs["input_ids"]

            # ---------------------------------------------------------
            # 2. Clone the cache
            # ---------------------------------------------------------
            #
            # Generation mutates DynamicCache as new tokens are decoded.
            # Each branch therefore needs its own copy.

            import copy

            cache = copy.deepcopy(state.past_key_values)

            # ---------------------------------------------------------
            # 3. Construct attention mask for:
            #
            #       cached prefix + continuation
            # ---------------------------------------------------------

            continuation_length = continuation_ids.shape[-1]

            attention_mask = torch.cat(
                [
                    state.attention_mask,
                    torch.ones(
                        (
                            state.attention_mask.shape[0],
                            continuation_length,
                        ),
                        dtype=state.attention_mask.dtype,
                        device=self.device,
                    ),
                ],
                dim=-1,
            )

            # ---------------------------------------------------------
            # 4. Generate using cached prefix
            # ---------------------------------------------------------

            with torch.inference_mode():

                outputs = self.model.generate(
                    input_ids=continuation_ids,
                    attention_mask=attention_mask,
                    past_key_values=cache,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # HuggingFace returns:
            #
            # [continuation tokens][new generated tokens]
            #
            # The cached prefix itself is not included.

            generated_tokens = outputs[0][continuation_length:]

            answer = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            ).strip()

            return answer

    @staticmethod
    def _compute_uncertainty_metrics(
        scores,
        generated_tokens,
    ) -> dict[str, float]:

        if not scores:
            return {}

        entropies = []
        logit_margins = []
        selected_probs = []
        selected_log_probs = []

        num_steps = min(
            len(scores),
            len(generated_tokens),
        )

        for step in range(num_steps):

            logits = scores[step][0].float()

            log_probs = torch.log_softmax(
                logits,
                dim=-1,
            )

            probs = torch.exp(log_probs)

            # Entropy of next-token distribution.
            entropy = -torch.sum(
                probs * log_probs
            )

            # Difference between highest and
            # second-highest logits.
            top2 = torch.topk(
                logits,
                k=2,
            ).values

            margin = top2[0] - top2[1]

            selected_token_id = int(
                generated_tokens[step].item()
            )

            selected_log_prob = (
                log_probs[selected_token_id]
            )

            selected_prob = torch.exp(
                selected_log_prob
            )

            entropies.append(
                float(entropy.item())
            )

            logit_margins.append(
                float(margin.item())
            )

            selected_probs.append(
                float(selected_prob.item())
            )

            selected_log_probs.append(
                float(selected_log_prob.item())
            )

        if not entropies:
            return {}

        entropy_array = torch.tensor(
            entropies,
            dtype=torch.float32,
        )

        margin_array = torch.tensor(
            logit_margins,
            dtype=torch.float32,
        )

        probability_array = torch.tensor(
            selected_probs,
            dtype=torch.float32,
        )

        log_probability_array = torch.tensor(
            selected_log_probs,
            dtype=torch.float32,
        )

        return {
            "mean_token_entropy":
                float(entropy_array.mean().item()),

            "max_token_entropy":
                float(entropy_array.max().item()),

            "min_token_entropy":
                float(entropy_array.min().item()),

            "std_token_entropy":
                float(
                    entropy_array.std(
                        unbiased=False
                    ).item()
                ),

            "mean_logit_margin":
                float(margin_array.mean().item()),

            "min_logit_margin":
                float(margin_array.min().item()),

            "std_logit_margin":
                float(
                    margin_array.std(
                        unbiased=False
                    ).item()
                ),

            "mean_selected_token_probability":
                float(probability_array.mean().item()),

            "min_selected_token_probability":
                float(probability_array.min().item()),

            "sequence_log_probability":
                float(
                    log_probability_array.sum().item()
                ),

            "mean_log_probability":
                float(
                    log_probability_array.mean().item()
                ),

            "perplexity":
                float(
                    torch.exp(
                        -log_probability_array.mean()
                    ).item()
                ),

            "uncertainty_steps":
                int(num_steps),
        }

    def generate(
        self,
        prompt: str,
        task_id: str,
        action: str,
        max_new_tokens: int | None = None,
        collect_uncertainty: bool = False,
    ) -> ActionResult:

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # =================================
        # TOKENIZATION
        # =================================

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        ).to(self.device)

        input_tokens = inputs["input_ids"].shape[-1]

        # =================================
        # TELEMETRY DEFAULTS
        # =================================

        cuda_time_ms = 0.0
        inference_wall_ms = 0.0

        peak_memory_mb = 0.0
        peak_extra_memory_mb = 0.0

        gpu_metrics = None

        memory_before = 0

        # =================================
        # PREPARE CUDA TELEMETRY
        # =================================

        if self.device == "cuda":

            torch.cuda.synchronize()

            memory_before = torch.cuda.memory_allocated()

            torch.cuda.reset_peak_memory_stats()

            cuda_start = torch.cuda.Event(
                enable_timing=True
            )

            cuda_end = torch.cuda.Event(
                enable_timing=True
            )

        # =================================
        # SINGLE INFERENCE + TELEMETRY WINDOW
        # =================================

        try:

            if self.gpu_monitor:
                self.gpu_monitor.start()

            # Wall clock encloses the CUDA
            # inference interval.
            wall_start = time.perf_counter()

            if self.device == "cuda":
                cuda_start.record()

            with torch.inference_mode():

                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,

                    return_dict_in_generate=collect_uncertainty,
                    output_scores=collect_uncertainty,
                )

            if self.device == "cuda":

                cuda_end.record()

                # Wait until all queued GPU work
                # has completed before stopping
                # the wall timer.
                torch.cuda.synchronize()

            wall_end = time.perf_counter()

        finally:

            if self.gpu_monitor:
                gpu_metrics = self.gpu_monitor.stop()

        # =================================
        # RUNTIME TELEMETRY
        # =================================

        latency_ms = (
            wall_end - wall_start
        ) * 1000.0

        inference_wall_ms = latency_ms

        if self.device == "cuda":

            cuda_time_ms = cuda_start.elapsed_time(
                cuda_end
            )

            peak_memory = (
                torch.cuda.max_memory_allocated()
            )

            peak_memory_mb = (
                peak_memory / (1024 ** 2)
            )

            peak_extra_memory_mb = max(
                0.0,
                (
                    peak_memory
                    - memory_before
                )
                / (1024 ** 2),
            )

        # =================================
        # DECODE RESULT
        # =================================

        if collect_uncertainty:
            sequences = outputs.sequences
        else:
            sequences = outputs

        generated_tokens = (
            sequences[0][input_tokens:]
        )

        uncertainty_metrics = {}

        if collect_uncertainty:
            uncertainty_metrics = (
                self._compute_uncertainty_metrics(
                    outputs.scores,
                    generated_tokens,
                )
            )

        output_tokens = len(
            generated_tokens
        )

        total_sequence_tokens = (
            input_tokens
            + output_tokens
        )

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        # =================================
        # RESULT
        # =================================

        return ActionResult(
            task_id=task_id,
            action=action,

            answer=answer,
            quality=0.0,

            # Layer 1: model workload
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            decoding_steps=output_tokens,

            # Layer 2: runtime
            latency_ms=latency_ms,
            cuda_time_ms=cuda_time_ms,
            inference_wall_ms=inference_wall_ms,

            peak_memory_mb=peak_memory_mb,
            peak_extra_memory_mb=(
                peak_extra_memory_mb
            ),

            # Layer 3: GPU hardware
            avg_power_w=(
                gpu_metrics.avg_power_w
                if gpu_metrics
                else 0.0
            ),

            peak_power_w=(
                gpu_metrics.peak_power_w
                if gpu_metrics
                else 0.0
            ),

            energy_j=(
                gpu_metrics.energy_j
                if gpu_metrics
                else 0.0
            ),

            avg_gpu_utilization=(
                gpu_metrics.avg_gpu_utilization
                if gpu_metrics
                else 0.0
            ),

            peak_gpu_utilization=(
                gpu_metrics.peak_gpu_utilization
                if gpu_metrics
                else 0.0
            ),

            avg_memory_utilization=(
                gpu_metrics.avg_memory_utilization
                if gpu_metrics
                else 0.0
            ),

            cost=0.0,

            metadata={
                "model_name": self.model_name,
                "device": self.device,
                "max_new_tokens": max_new_tokens,
                "total_sequence_tokens":
                    total_sequence_tokens,

                "gpu_sample_count": (
                    gpu_metrics.sample_count
                    if gpu_metrics
                    else 0
                ),

                "uncertainty_collected":
                    collect_uncertainty,

                **uncertainty_metrics,

            },
        )