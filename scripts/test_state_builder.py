from robustcompute.datasets.gsm8k import GSM8KDataset
from robustcompute.models.llm import LocalLLM
from robustcompute.actions.base_inference import BaseInference
from robustcompute.state.state_builder import StateBuilder
import numpy as np


def main():

    dataset = GSM8KDataset(
        split="train"
    )

    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens=256,
    )

    base_inference = BaseInference(
        llm=llm,
        max_new_tokens=96,
    )

    state_builder = StateBuilder(
        base_max_new_tokens=96,
    )

    task = dataset[0]

    base_result = (
        base_inference.execute(task)
    )

    structured = state_builder.build_structured(
        task,
        base_result,
    )

    embedding = state_builder.build_embedding(
        task,
    )

    state = state_builder.build(
        task,
        base_result,
    )

    print("\nStructured dimension:")
    print(structured.shape)

    print("\nEmbedding dimension:")
    print(embedding.shape)

    print("\nCombined state dimension:")
    print(state.shape)

    print("\nEmbedding L2 norm:")
    print(np.linalg.norm(embedding))

    print("\nSTRUCTURED FEATURES")

    for name, value in zip(
        state_builder.feature_names(),
        structured,
    ):
        print(f"{name:30s}: {value}")

    print(
        "\nState dimension:",
        state.shape,
    )


if __name__ == "__main__":
    main()