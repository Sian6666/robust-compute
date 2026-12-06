import copy

import torch

from robustcompute.models.llm import LocalLLM


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def main():

    llm = LocalLLM(
        model_name=MODEL_NAME,
        max_new_tokens=64,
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
    # PREFILL SHARED PREFIX
    # =========================================================

    state = llm.prefill(shared_prompt)

    continuation_ids = llm.tokenizer(
        continuation,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"].to(llm.device)

    # =========================================================
    # CACHED FORWARD PASS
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

        cached_output = llm.model(
            input_ids=continuation_ids,
            attention_mask=cached_attention_mask,
            past_key_values=copy.deepcopy(
                state.past_key_values
            ),
            use_cache=True,
        )

    cached_logits = cached_output.logits[:, -1, :]

    # =========================================================
    # UNCACHED FORWARD PASS
    # =========================================================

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

        uncached_output = llm.model(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            use_cache=False,
        )

    uncached_logits = uncached_output.logits[:, -1, :]

    # =========================================================
    # COMPARE
    # =========================================================

    difference = (
        cached_logits.float()
        - uncached_logits.float()
    ).abs()

    max_difference = difference.max().item()
    mean_difference = difference.mean().item()

    cached_next = torch.argmax(
        cached_logits,
        dim=-1,
    ).item()

    uncached_next = torch.argmax(
        uncached_logits,
        dim=-1,
    ).item()

    print("\n" + "=" * 70)
    print("LOGIT COMPARISON")
    print("=" * 70)

    print(
        "Max absolute logit difference:",
        max_difference,
    )

    print(
        "Mean absolute logit difference:",
        mean_difference,
    )

    print()

    print(
        "Cached next token:",
        cached_next,
        repr(
            llm.tokenizer.decode(
                [cached_next]
            )
        ),
    )

    print(
        "Uncached next token:",
        uncached_next,
        repr(
            llm.tokenizer.decode(
                [uncached_next]
            )
        ),
    )

    print(
        "\nSame argmax:",
        cached_next == uncached_next,
    )

    # =========================================================
    # TOP-5 TOKENS
    # =========================================================

    cached_top = torch.topk(
        cached_logits[0],
        k=5,
    )

    uncached_top = torch.topk(
        uncached_logits[0],
        k=5,
    )

    print("\nCached top 5:")

    for token, score in zip(
        cached_top.indices,
        cached_top.values,
    ):
        print(
            repr(
                llm.tokenizer.decode(
                    [token.item()]
                )
            ),
            float(score),
        )

    print("\nUncached top 5:")

    for token, score in zip(
        uncached_top.indices,
        uncached_top.values,
    ):
        print(
            repr(
                llm.tokenizer.decode(
                    [token.item()]
                )
            ),
            float(score),
        )


if __name__ == "__main__":
    main()