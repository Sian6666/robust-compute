import copy
import statistics
import time

import torch

from robustcompute.models.llm import LocalLLM


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
RUNS = 10


def timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    result = fn()

    if device == "cuda":
        torch.cuda.synchronize()

    return result, (time.perf_counter() - start) * 1000


def forward(llm, ids, mask, cache=None):
    with torch.inference_mode():
        return llm.model(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )


def main():
    llm = LocalLLM(model_name=MODEL_NAME)

    base_context = (
        "A mathematical word problem requires identifying "
        "the relevant quantities and relationships. "
    )

    prompt = (
        base_context * 20
        + "\nQuestion: Janet has 3 apples and buys 4 more."
    )

    continuations = [
        "\nAnswer briefly.",
        "\nSolve carefully step by step.",
    ]

    state = llm.prefill(prompt)

    prefix_ids = state.input_ids

    branches = [
        llm.tokenizer(
            c,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(llm.device)
        for c in continuations
    ]

    print("Prefix tokens:", prefix_ids.shape[-1])

    uncached_times = []
    cached_times = []

    for _ in range(RUNS):

        def uncached():
            for branch in branches:
                ids = torch.cat([prefix_ids, branch], dim=-1)
                forward(llm, ids, torch.ones_like(ids))

        _, uncached_ms = timed(uncached, llm.device)

        def cached():
            shared, prefill_ms = timed(
                lambda: llm.prefill(prompt),
                llm.device,
            )

            clone_total_ms = 0.0
            continuation_total_ms = 0.0

            for i, branch in enumerate(branches):

                if i < len(branches) - 1:
                    cache, clone_ms = timed(
                        lambda: copy.deepcopy(shared.past_key_values),
                        llm.device,
                    )
                    clone_total_ms += clone_ms
                else:
                    # Last branch consumes the original cache.
                    # Do not reuse shared.past_key_values afterward.
                    cache = shared.past_key_values

                mask = torch.ones(
                    (1, shared.input_ids.shape[-1] + branch.shape[-1]),
                    dtype=shared.attention_mask.dtype,
                    device=llm.device,
                )

                _, continuation_ms = timed(
                    lambda: forward(llm, branch, mask, cache),
                    llm.device,
                )
                continuation_total_ms += continuation_ms

            return {
                "prefill_ms": prefill_ms,
                "clone_ms": clone_total_ms,
                "continuation_ms": continuation_total_ms,
            }

        breakdown, cached_ms = timed(cached, llm.device)

        print(
            f"Prefill={breakdown['prefill_ms']:.2f} ms | "
            f"Clone={breakdown['clone_ms']:.2f} ms | "
            f"Continuation={breakdown['continuation_ms']:.2f} ms | "
            f"Total={cached_ms:.2f} ms"
        )

        uncached_times.append(uncached_ms)
        cached_times.append(cached_ms)

    u = statistics.median(uncached_times)
    c = statistics.median(cached_times)

    print(f"Uncached median: {u:.2f} ms")
    print(f"Cached median:   {c:.2f} ms")
    print(f"Speedup:         {u / c:.3f}x")


if __name__ == "__main__":
    main()