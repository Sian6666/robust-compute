## 1. Core Research Motivation

RobustCompute studies whether an inference controller can decide
whether additional computation is worth spending on a particular
input, rather than applying the same expensive inference strategy to
every request.

The current experiment compares:

BASE: initial low-cost inference.

STOP: accept the BASE result and spend no additional inference
resources.

REASON: perform a fresh, more deliberate reasoning pass.

For an action (a), marginal quality is:
$$
[
\Delta {=tex}Q(x,a)=Q(\text{after action }{=tex}a)-Q(\text{current}{=tex})
]
$$
For the current binary experiment:
$$
[ \Delta {=tex}Q_{\text{STOP}{=tex}}=0 ]
$$
and:
$$
[ \Delta {=tex}Q_{\text{REASON}{=tex}} =
Q_{\text{REASON}{=tex}}-Q_{\text{BASE}{=tex}} ]
$$
The eventual system generalizes this to heterogeneous actions such as
STOP, REASON, RETRIEVE, EXECUTE, VERIFY, and ESCALATE.

## 2. Current Experimental Setup

Model

Qwen/Qwen2.5-1.5B-Instruct

Local inference on CUDA

Greedy deterministic generation (do_sample=False)

Hardware

NVIDIA GeForce RTX 4060 Laptop GPU

8 GB class VRAM

Dataset

GSM8K training examples

500 frozen counterfactual traces

Exact numeric-answer evaluation

No LLM-as-judge evaluation

BASE

Maximum new tokens: 96

Prompt requests minimal calculation and short mathematical
expressions.

REASON

Maximum new tokens: 512

Explicit step-by-step reasoning strategy.

Evaluation principle

During the current offline research stage, both STOP and REASON outcomes
are available for each task. This produces counterfactual
supervision for learning whether additional computation would have
been useful.

At deployment, the goal is to predict action utility first and execute
only the selected action.

## 3. Telemetry System Successfully Implemented

RobustCompute currently captures four layers of information.

Layer 1 --- Model workload

Input tokens

Output tokens

Total tokens

Decoding steps

Layer 2 --- Runtime / CUDA

Wall-clock inference latency

CUDA execution time

Peak GPU memory

Incremental peak GPU memory

Layer 3 --- GPU hardware

Average GPU power

Peak GPU power

Estimated GPU energy

Average GPU utilization

Peak GPU utilization

Average memory utilization

GPU energy is estimated by integrating sampled NVML GPU power over
inference time. It is GPU energy, not whole-system energy.

Layer 4 --- Outcome

Exact-answer quality

Marginal quality improvement

Selected action

Incremental action cost

End-to-end path cost

This creates the evidence chain:

Inference action
    ↓
Token workload
    ↓
CUDA execution
    ↓
GPU utilization / memory
    ↓
Power and energy
    ↓
Answer quality
    ↓
Marginal quality per additional resource

## 4. 500-Task Counterfactual Experiment

The final frozen dataset contains 500 GSM8K tasks.

Quality results

Metric                 Result

BASE accuracy       20.6%
STOP accuracy       20.6%
REASON accuracy     70.8%

The marginal effect of REASON was:

| $\Delta Q_{\text{REASON}}$ | Tasks | Percentage | Meaning |
|---|---|---|---|
| +1 | **270** | **54.0%**|  REASON fixed an incorrect BASE answer |
| 0  |  **211**  |  **42.2%**  |  REASON produced no quality improvement |
| -1   |  **19**  |   **3.8%** |  REASON harmed a correct BASE answer |

Therefore:
$$
\boxed{46.0\% \text{ of requests received no quality benefit from REASON}}
$$
This is one of the strongest empirical motivations for routing.

Presentation takeaway

More inference-time computation is not universally useful.

REASON is highly beneficial on many inputs, but on nearly half of the
observed tasks it provides no quality gain, and on a small subset it
makes the answer worse.

## 5. Resource Cost of Additional Reasoning

Across the earlier 100-task pilot, REASON was substantially more
expensive than BASE.

| Metric | BASE | REASON | Approx. REASON/BASE |
|---|---|---|---|
| Mean output tokens | 45.22 | 281.74 | 6.23× |
| Mean latency | 1,196.85 ms | 7,406.70 ms | 6.19× |
| Mean GPU energy | 72.723 J | 458.356 J | 6.30× |

This establishes the central trade-off:
$$
\text{additional reasoning}
\quad\Longrightarrow\quad
\text{potential quality gain + substantial resource cost}
$$

The routing problem is therefore not merely "which answer is better?"
but:

For this particular request, is the expected marginal quality
improvement worth the additional computation?