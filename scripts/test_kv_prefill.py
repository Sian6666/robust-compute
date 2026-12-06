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

    print("\n1. PREFILLING SHARED PREFIX")

    state = llm.prefill(shared_prompt)

    print(
        f"Shared prefix: {state.input_tokens} tokens"
    )

    print(
        f"Prefill latency: "
        f"{state.prefill_latency_ms:.2f} ms"
    )

    # =========================================================
    # BASE BRANCH
    # =========================================================

    base_continuation = """

Answer directly with minimal computation.
End with exactly:
FINAL_ANSWER: <number>
"""

    print("\n2. BASE BRANCH")

    base_answer = llm.generate_from_state(
        state=state,
        continuation=base_continuation,
        max_new_tokens=64,
    )

    print(base_answer)

    # =========================================================
    # REASON BRANCH
    # =========================================================

    reason_continuation = """

Solve the problem carefully step by step.
End with exactly:
FINAL_ANSWER: <number>
"""

    print("\n3. REASON BRANCH")

    reason_answer = llm.generate_from_state(
        state=state,
        continuation=reason_continuation,
        max_new_tokens=128,
    )

    print(reason_answer)

    print("\nSUCCESS")


if __name__ == "__main__":
    main()