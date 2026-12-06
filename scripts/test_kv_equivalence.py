import copy

import torch

from robustcompute.models.llm import LocalLLM


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def main():

    llm = LocalLLM(
        model_name=MODEL_NAME,
        max_new_tokens=128,
    )

    shared_prompt = """
Question:
Janet has 3 apples and buys 4 more apples.

Choose an inference strategy to answer the question.
""".strip()

    continuation = """

Solve the problem carefully step by step.
End with exactly:
FINAL_ANSWER: <number>
"""

    # =========================================================
    # PREFILL
    # =========================================================

    state = llm.prefill(shared_prompt)

    continuation_ids = llm.tokenizer(
        continuation,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"].to(llm.device)

    # =========================================================
    # CACHED
    # =========================================================

    cached_attention_mask = torch.cat(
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

    with torch.inference_mode():

        cached_outputs = llm.model.generate(
            input_ids=continuation_ids,
            attention_mask=cached_attention_mask,
            past_key_values=copy.deepcopy(
                state.past_key_values
            ),
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=llm.tokenizer.eos_token_id,
        )

    cached_generated = cached_outputs[
        0,
        continuation_ids.shape[-1]:
    ]

    # =========================================================
    # UNCACHED
    # =========================================================
    #
    # Reconstruct EXACTLY the same complete token sequence:
    #
    # [cached prefix][continuation]
    #

    full_input_ids = torch.cat(
        [
            state.input_ids,
            continuation_ids,
        ],
        dim=-1,
    )

    full_attention_mask = torch.ones_like(
        full_input_ids
    )

    with torch.inference_mode():

        uncached_outputs = llm.model.generate(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=llm.tokenizer.eos_token_id,
        )

    uncached_generated = uncached_outputs[
        0,
        full_input_ids.shape[-1]:
    ]

    # =========================================================
    # COMPARE
    # =========================================================

    cached_text = llm.tokenizer.decode(
        cached_generated,
        skip_special_tokens=True,
    ).strip()

    uncached_text = llm.tokenizer.decode(
        uncached_generated,
        skip_special_tokens=True,
    ).strip()

    tokens_equal = torch.equal(
        cached_generated,
        uncached_generated,
    )

    print("\n" + "=" * 70)
    print("CACHED OUTPUT")
    print("=" * 70)
    print(cached_text)

    print("\n" + "=" * 70)
    print("UNCACHED OUTPUT")
    print("=" * 70)
    print(uncached_text)

    print("\n" + "=" * 70)
    print("EQUIVALENCE")
    print("=" * 70)

    print(
        "Cached generated tokens:",
        cached_generated.shape[-1],
    )

    print(
        "Uncached generated tokens:",
        uncached_generated.shape[-1],
    )

    print(
        "Exact token equality:",
        tokens_equal,
    )

    print(
        "Exact text equality:",
        cached_text == uncached_text,
    )

    if not tokens_equal:
        min_len = min(
            cached_generated.shape[-1],
            uncached_generated.shape[-1],
        )

        differences = (
            cached_generated[:min_len]
            != uncached_generated[:min_len]
        ).nonzero()

        if len(differences) > 0:
            first_difference = int(
                differences[0].item()
            )

            print(
                "First token difference:",
                first_difference,
            )


if __name__ == "__main__":
    main()