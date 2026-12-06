from robustcompute.models.llm import LocalLLM
from robustcompute.datasets.gsm8k import GSM8KDataset
from robustcompute.actions.base_inference import BaseInference


dataset = GSM8KDataset(
    split="train"
)

task = dataset[0]

llm = LocalLLM(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    max_new_tokens=96,
)

base = BaseInference(
    llm=llm,
    max_new_tokens=96,
)

result = base.execute(
    task,
    collect_uncertainty=True,
)

print("\nANSWER")
print("------")
print(result.answer)

print("\nQUALITY")
print("-------")
print(result.quality)

print("\nTOKENS")
print("------")
print("output_tokens:", result.output_tokens)
print(
    "uncertainty_steps:",
    result.metadata["uncertainty_steps"],
)
print(
    "steps_match:",
    result.output_tokens
    == result.metadata["uncertainty_steps"],
)

print("\nUNCERTAINTY")
print("-----------")

uncertainty_keys = [
    "mean_token_entropy",
    "max_token_entropy",
    "min_token_entropy",
    "std_token_entropy",
    "mean_logit_margin",
    "min_logit_margin",
    "std_logit_margin",
    "mean_selected_token_probability",
    "min_selected_token_probability",
    "sequence_log_probability",
    "mean_log_probability",
    "perplexity",
]

for key in uncertainty_keys:
    print(
        f"{key}: "
        f"{result.metadata[key]}"
    )