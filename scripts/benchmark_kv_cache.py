import copy
import statistics
import time

import torch

from robustcompute.models.llm import LocalLLM


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

WARMUP_RUNS = 1
MEASURED_RUNS = 5
MAX_NEW_TOKENS = 32


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed_call(fn, device):
    synchronize(device)
    start = time.perf_counter()

    result = fn()

    synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return result, elapsed_ms


def generate(llm, input_ids, attention_mask, cache=None):
    with torch.inference_mode():
        return llm.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            max_new_tokens=MAX_NEW_TOKENS,
            min_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=llm.tokenizer.eos_token_id,
        )


def run_uncached(llm, prefix_ids, branches):
    total_ms = 0.0

    for continuation_ids in branches:
        full_ids = torch.cat(
            [prefix_ids, continuation_ids],
            dim=-1,
        )

        mask = torch.ones_like(full_ids)

        _, elapsed = timed_call(
            lambda: generate(llm, full_ids, mask),
            llm.device,
        )

        total_ms += elapsed

    return total_ms


def run_cached(llm, prompt, branches):
    state, prefill_ms = timed_call(
        lambda: llm.prefill(prompt),
        llm.device,
    )

    copy_ms = 0.0
    generation_ms = 0.0

    for continuation_ids in branches:
        cache, elapsed = timed_call(
            lambda: copy.deepcopy(state.past_key_values),
            llm.device,
        )
        copy_ms += elapsed

        mask = torch.cat(
            [
                state.attention_mask,
                torch.ones(
                    (
                        1,
                        continuation_ids.shape[-1],
                    ),
                    dtype=state.attention_mask.dtype,
                    device=llm.device,
                ),
            ],
            dim=-1,
        )

        _, elapsed = timed_call(
            lambda: generate(
                llm,
                continuation_ids,
                mask,
                cache,
            ),
            llm.device,
        )

        generation_ms += elapsed

    return {
        "prefill_ms": prefill_ms,
        "copy_ms": copy_ms,
        "generation_ms": generation_ms,
        "total_ms": prefill_ms + copy_ms + generation_ms,
    }


def main():
    llm = LocalLLM(
        model_name=MODEL_NAME,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    base_context = (
        "A mathematical word problem requires identifying "
        "the relevant quantities, understanding the relationships "
        "between them, and computing the correct numerical answer. "
    )

    shared_prompt = (
        base_context * 15
        + "\n\nQuestion: Janet has 3 apples and buys 4 more. "
        + "How many apples does she have?\n\n"
    )

    continuations = [
        "\nGive only the final numerical answer.",
        "\nSolve step by step and give the final answer.",
    ]

    branches = [
        llm.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(llm.device)
        for text in continuations
    ]

    # Build the exact tokenized prefix used in both paths.
    initial_state = llm.prefill(shared_prompt)
    prefix_ids = initial_state.input_ids

    print(f"\nDevice: {llm.device}")
    print(f"Shared prefix tokens: {prefix_ids.shape[-1]}")
    print(f"Branches: {len(branches)}")
    print(f"Generated tokens per branch: {MAX_NEW_TOKENS}")

    print("\nWarming up...")

    for _ in range(WARMUP_RUNS):
        run_uncached(llm, prefix_ids, branches)
        run_cached(llm, shared_prompt, branches)

    uncached_times = []
    cached_results = []

    print("\nBenchmarking...")

    for i in range(MEASURED_RUNS):
        # Alternate execution order to reduce ordering bias.
        if i % 2 == 0:
            uncached = run_uncached(llm, prefix_ids, branches)
            cached = run_cached(llm, shared_prompt, branches)
        else:
            cached = run_cached(llm, shared_prompt, branches)
            uncached = run_uncached(llm, prefix_ids, branches)

        uncached_times.append(uncached)
        cached_results.append(cached)

        print(
            f"Run {i + 1}: "
            f"uncached={uncached:.2f} ms | "
            f"cached={cached['total_ms']:.2f} ms"
        )

    uncached_mean = statistics.mean(uncached_times)

    cached_mean = statistics.mean(
        result["total_ms"]
        for result in cached_results
    )

    prefill_mean = statistics.mean(
        result["prefill_ms"]
        for result in cached_results
    )

    copy_mean = statistics.mean(
        result["copy_ms"]
        for result in cached_results
    )

    generation_mean = statistics.mean(
        result["generation_ms"]
        for result in cached_results
    )

    speedup = uncached_mean / cached_mean

    print("\n" + "=" * 60)
    print("KV-CACHE BENCHMARK RESULTS")
    print("=" * 60)

    print(f"Uncached total:      {uncached_mean:.2f} ms")
    print(f"Cached total:        {cached_mean:.2f} ms")
    print(f"  Shared prefill:    {prefill_mean:.2f} ms")
    print(f"  Cache cloning:     {copy_mean:.2f} ms")
    print(f"  Branch generation: {generation_mean:.2f} ms")
    print(f"Speedup:             {speedup:.3f}x")

    print("=" * 60)


if __name__ == "__main__":
    main()
