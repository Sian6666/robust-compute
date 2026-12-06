import csv
import os
from pathlib import Path

from robustcompute.actions.hotpot_base import HotpotBaseInference
from robustcompute.actions.hotpot_reason import HotpotReasonAction
from robustcompute.actions.retrieve import RetrieveAction
from robustcompute.datasets.hotpotqa import HotpotQADataset
from robustcompute.evaluation.hotpotqa import (
    token_f1_hotpotqa,
    supporting_title_recall,
)
from robustcompute.models.llm import LocalLLM
from robustcompute.retrieval.dense_retriever import DenseRetriever

import hashlib
import json

import platform
import random
import subprocess

import numpy as np
import torch
import transformers


START_INDEX = 100
NUM_TASKS = 200
END_INDEX = START_INDEX + NUM_TASKS

BATCH_NAME = f"hotpotqa_{START_INDEX}_{END_INDEX - 1}"

OUTPUT_PATH = Path(
    f"data/traces/{BATCH_NAME}.csv"
)

CHECKPOINT_PATH = Path(
    f"data/traces/{BATCH_NAME}_checkpoint.csv"
)

MANIFEST_PATH = Path(
    f"data/traces/{BATCH_NAME}_manifest.json"
)

RANDOM_SEED = 42

ENVIRONMENT_PATH = Path(
    f"data/traces/{BATCH_NAME}_environment.json"
)

LLM_REVISION = (
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

EMBEDDING_REVISION = (
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)

HF_CACHE = Path.home() / ".cache/huggingface/hub"

LLM_SNAPSHOT = (
    HF_CACHE
    / "models--Qwen--Qwen2.5-1.5B-Instruct"
    / "snapshots"
    / LLM_REVISION
)

EMBEDDING_SNAPSHOT = (
    HF_CACHE
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / EMBEDDING_REVISION
)

FIELDNAMES = [
    # --------------------------------------------------
    # Identity
    # --------------------------------------------------
    "task_id",
    "dataset",
    "question",
    "ground_truth",

    # --------------------------------------------------
    # BASE
    # --------------------------------------------------
    "base_answer",
    "base_em",
    "base_f1",
    "base_input_tokens",
    "base_output_tokens",
    "base_total_tokens",
    "base_decoding_steps",
    "base_latency_ms",
    "base_cuda_time_ms",
    "base_inference_wall_ms",
    "base_peak_memory_mb",
    "base_peak_extra_memory_mb",
    "base_avg_power_w",
    "base_peak_power_w",
    "base_energy_j",
    "base_avg_gpu_utilization",
    "base_peak_gpu_utilization",
    "base_avg_memory_utilization",

    # --------------------------------------------------
    # REASON
    # --------------------------------------------------
    "reason_answer",
    "reason_em",
    "reason_f1",
    "delta_reason_em",
    "delta_reason_f1",
    "reason_input_tokens",
    "reason_output_tokens",
    "reason_total_tokens",
    "reason_decoding_steps",
    "reason_latency_ms",
    "reason_cuda_time_ms",
    "reason_inference_wall_ms",
    "reason_peak_memory_mb",
    "reason_peak_extra_memory_mb",
    "reason_avg_power_w",
    "reason_peak_power_w",
    "reason_energy_j",
    "reason_avg_gpu_utilization",
    "reason_peak_gpu_utilization",
    "reason_avg_memory_utilization",

    # --------------------------------------------------
    # RETRIEVE
    # --------------------------------------------------
    "retrieve_answer",
    "retrieve_em",
    "retrieve_f1",
    "delta_retrieve_em",
    "delta_retrieve_f1",
    "retrieve_input_tokens",
    "retrieve_output_tokens",
    "retrieve_total_tokens",
    "retrieve_decoding_steps",
    "retrieve_generation_latency_ms",
    "retrieve_cuda_time_ms",
    "retrieve_inference_wall_ms",
    "retrieve_peak_memory_mb",
    "retrieve_peak_extra_memory_mb",
    "retrieve_avg_power_w",
    "retrieve_peak_power_w",
    "retrieve_energy_j",
    "retrieve_avg_gpu_utilization",
    "retrieve_peak_gpu_utilization",
    "retrieve_avg_memory_utilization",

    # Retrieval-specific cost
    "retrieval_latency_ms",
    "retrieve_total_action_latency_ms",

    # Retrieval diagnostics
    "retrieved_title_1",
    "retrieved_title_2",
    "retrieval_score_1",
    "retrieval_score_2",
    "support_recall",
    "matched_support_titles",
    "missed_support_titles",
]


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def save_environment_snapshot():
    snapshot = {
        "random_seed": RANDOM_SEED,
        "git_commit": get_git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
    }

    if ENVIRONMENT_PATH.exists():
        existing = json.loads(
            ENVIRONMENT_PATH.read_text(encoding="utf-8")
        )

        if existing != snapshot:
            raise RuntimeError(
                "Environment differs from the recorded snapshot. "
                "Refusing to resume."
            )

        print("Environment snapshot verified.")
        return

    if CHECKPOINT_PATH.exists() or OUTPUT_PATH.exists():
        raise RuntimeError(
            "Trace files already exist without an environment snapshot."
        )

    ENVIRONMENT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ENVIRONMENT_PATH.write_text(
        json.dumps(snapshot, indent=2),
        encoding="utf-8",
    )

    print("Environment snapshot created.")
    print(json.dumps(snapshot, indent=2))



def result_telemetry(prefix, result):
    return {
        f"{prefix}_input_tokens":
            result.input_tokens,

        f"{prefix}_output_tokens":
            result.output_tokens,

        f"{prefix}_total_tokens":
            result.total_tokens,

        f"{prefix}_decoding_steps":
            result.decoding_steps,

        f"{prefix}_cuda_time_ms":
            result.cuda_time_ms,

        f"{prefix}_inference_wall_ms":
            result.inference_wall_ms,

        f"{prefix}_peak_memory_mb":
            result.peak_memory_mb,

        f"{prefix}_peak_extra_memory_mb":
            result.peak_extra_memory_mb,

        f"{prefix}_avg_power_w":
            result.avg_power_w,

        f"{prefix}_peak_power_w":
            result.peak_power_w,

        f"{prefix}_energy_j":
            result.energy_j,

        f"{prefix}_avg_gpu_utilization":
            result.avg_gpu_utilization,

        f"{prefix}_peak_gpu_utilization":
            result.peak_gpu_utilization,

        f"{prefix}_avg_memory_utilization":
            result.avg_memory_utilization,
    }


def save_rows(path, rows):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temp_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()
        writer.writerows(rows)

    # Atomic replacement reduces the chance of
    # corrupting the checkpoint.
    os.replace(
        temp_path,
        path,
    )


def load_checkpoint():

    if not CHECKPOINT_PATH.exists():
        return []

    with open(
        CHECKPOINT_PATH,
        "r",
        newline="",
        encoding="utf-8",
    ) as f:

        return list(
            csv.DictReader(f)
        )


def verify_experiment_manifest(dataset):
    records = [
        {
            "task_id": str(dataset[i].task_id),
            "question": str(dataset[i].question),
            "ground_truth": str(dataset[i].ground_truth),
        }
        for i in range(START_INDEX, END_INDEX)
    ]

    serialized = json.dumps(
        records,
        sort_keys=True,
        ensure_ascii=False,
    )

    dataset_hash = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    manifest = {
        "dataset": "HotpotQA",
        "dataset_split": "train",
        "start_index": START_INDEX,
        "end_index_exclusive": END_INDEX,
        "num_tasks": NUM_TASKS,
        "dataset_sha256": dataset_hash,
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "base_max_new_tokens": 64,
        "reason_max_new_tokens": 256,
        "retrieve_max_new_tokens": 64,
        "retrieve_top_k": 2,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "output_path": str(OUTPUT_PATH),
    }

    if MANIFEST_PATH.exists():
        existing = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

        if any(
            existing.get(key) != value
            for key, value in manifest.items()
        ):
            raise RuntimeError(
                "Experiment configuration or dataset changed. "
                "Refusing to resume this batch."
            )

        print("Experiment manifest verified.")
        return

    if CHECKPOINT_PATH.exists() or OUTPUT_PATH.exists():
        raise RuntimeError(
            "Existing trace files found without a manifest. "
            "Refusing to create an unverifiable manifest."
        )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Experiment manifest created.")
    print(f"Dataset SHA-256: {dataset_hash}")


def main():

    print("Loading HotpotQA...")
    dataset = HotpotQADataset(
        split="train"
    )

    verify_experiment_manifest(dataset)
    save_environment_snapshot()
    set_random_seed(RANDOM_SEED)
    
    required_files = [
        LLM_SNAPSHOT / "config.json",
        EMBEDDING_SNAPSHOT / "modules.json",
    ]

    for path in required_files:
        if not path.is_file():
            raise RuntimeError(
                f"Required model snapshot file missing: {path}"
            )

    print("Pinned model snapshots verified.")

    print("Loading LLM...")
    llm = LocalLLM(
        model_name=str(LLM_SNAPSHOT)
    )

    print("Loading dense retriever...")
    retriever = DenseRetriever(
        model_name=str(EMBEDDING_SNAPSHOT)
    )

    base = HotpotBaseInference(
        llm=llm,
        max_new_tokens=64,
    )

    reason = HotpotReasonAction(
        llm=llm,
        max_new_tokens=256,
    )

    retrieve = RetrieveAction(
        llm=llm,
        retriever=retriever,
        top_k=2,
        max_new_tokens=64,
    )

    rows = load_checkpoint()

    assert END_INDEX <= len(dataset), (
        f"Requested indices 0..{END_INDEX - 1}, "
        f"but dataset contains only {len(dataset)} tasks"
    )

    expected_ids = {
        str(dataset[i].task_id)
        for i in range(START_INDEX, END_INDEX)
    }

    saved_ids = [row["task_id"] for row in rows]

    if len(saved_ids) != len(set(saved_ids)):
        raise RuntimeError("Duplicate task IDs in checkpoint")

    unexpected = set(saved_ids) - expected_ids

    if unexpected:
        raise RuntimeError(
            f"Checkpoint contains out-of-range IDs: "
            f"{sorted(unexpected)[:5]}"
        )


    completed_ids = {
        row["task_id"]
        for row in rows
    }

    print(
        f"Checkpoint contains "
        f"{len(rows)} completed tasks."
    )

    for i in range(START_INDEX, END_INDEX):

        task = dataset[i]

        if task.task_id in completed_ids:
            print(
                f"[{i - START_INDEX + 1}/{NUM_TASKS}] "
                f"{task.task_id} already completed."
            )
            continue

        print("\n" + "=" * 80)
        print(
            f"[{i + 1}/{NUM_TASKS}] "
            f"{task.task_id}"
        )
        print("=" * 80)
        print(task.question)

        # ==================================================
        # BASE
        # ==================================================

        print("  Running BASE...")

        base_result = base.execute(task)

        base_em = float(
            base_result.quality
        )

        base_f1 = token_f1_hotpotqa(
            base_result.answer,
            task.ground_truth,
        )

        # ==================================================
        # REASON
        # ==================================================

        print("  Running REASON...")

        reason_result = reason.execute(task)

        reason_em = float(
            reason_result.quality
        )

        reason_f1 = token_f1_hotpotqa(
            reason_result.answer,
            task.ground_truth,
        )

        # ==================================================
        # RETRIEVE
        # ==================================================

        print("  Running RETRIEVE...")

        retrieve_result = retrieve.execute(
            task
        )

        retrieve_em = float(
            retrieve_result.quality
        )

        retrieve_f1 = token_f1_hotpotqa(
            retrieve_result.answer,
            task.ground_truth,
        )

        # ==================================================
        # RETRIEVAL DIAGNOSTICS
        # ==================================================

        retrieved_titles = (
            retrieve_result.metadata[
                "retrieved_titles"
            ]
        )

        retrieved_scores = (
            retrieve_result.metadata[
                "retrieved_scores"
            ]
        )

        support_recall, matched, missed = (
            supporting_title_recall(
                retrieved_titles=
                    retrieved_titles,
                supporting_facts=
                    task.metadata[
                        "supporting_facts"
                    ],
            )
        )

        # ==================================================
        # BUILD TRACE ROW
        # ==================================================

        row = {
            "task_id":
                task.task_id,

            "dataset":
                task.dataset,

            "question":
                task.question,

            "ground_truth":
                task.ground_truth,

            # BASE
            "base_answer":
                base_result.answer,

            "base_em":
                base_em,

            "base_f1":
                base_f1,

            "base_latency_ms":
                base_result.latency_ms,

            # REASON
            "reason_answer":
                reason_result.answer,

            "reason_em":
                reason_em,

            "reason_f1":
                reason_f1,

            "delta_reason_em":
                reason_em - base_em,

            "delta_reason_f1":
                reason_f1 - base_f1,

            "reason_latency_ms":
                reason_result.latency_ms,

            # RETRIEVE
            "retrieve_answer":
                retrieve_result.answer,

            "retrieve_em":
                retrieve_em,

            "retrieve_f1":
                retrieve_f1,

            "delta_retrieve_em":
                retrieve_em - base_em,

            "delta_retrieve_f1":
                retrieve_f1 - base_f1,

            "retrieve_generation_latency_ms":
                retrieve_result.latency_ms,

            "retrieval_latency_ms":
                retrieve_result.metadata[
                    "retrieval_latency_ms"
                ],

            "retrieve_total_action_latency_ms":
                retrieve_result.metadata[
                    "total_action_latency_ms"
                ],

            # Diagnostics
            "retrieved_title_1":
                (
                    retrieved_titles[0]
                    if len(retrieved_titles) > 0
                    else ""
                ),

            "retrieved_title_2":
                (
                    retrieved_titles[1]
                    if len(retrieved_titles) > 1
                    else ""
                ),

            "retrieval_score_1":
                (
                    retrieved_scores[0]
                    if len(retrieved_scores) > 0
                    else ""
                ),

            "retrieval_score_2":
                (
                    retrieved_scores[1]
                    if len(retrieved_scores) > 1
                    else ""
                ),

            "support_recall":
                support_recall,

            "matched_support_titles":
                " | ".join(matched),

            "missed_support_titles":
                " | ".join(missed),
        }

        row.update(
            result_telemetry(
                "base",
                base_result,
            )
        )

        row.update(
            result_telemetry(
                "reason",
                reason_result,
            )
        )

        row.update(
            result_telemetry(
                "retrieve",
                retrieve_result,
            )
        )

        rows.append(row)

        # ==================================================
        # CHECKPOINT AFTER EVERY TASK
        # ==================================================

        save_rows(
            CHECKPOINT_PATH,
            rows,
        )

        completed_ids.add(
            task.task_id
        )

        print(
            f"  BASE     "
            f"EM={base_em:.0f} "
            f"F1={base_f1:.3f}"
        )

        print(
            f"  REASON   "
            f"EM={reason_em:.0f} "
            f"F1={reason_f1:.3f} "
            f"ΔF1={reason_f1 - base_f1:+.3f}"
        )

        print(
            f"  RETRIEVE "
            f"EM={retrieve_em:.0f} "
            f"F1={retrieve_f1:.3f} "
            f"ΔF1={retrieve_f1 - base_f1:+.3f}"
        )

        print(
            f"  Support recall="
            f"{support_recall:.2f}"
        )

        print(
            f"  Checkpoint saved "
            f"({len(rows)}/{NUM_TASKS})"
        )

    # ======================================================
    # FINAL OUTPUT
    # ======================================================

    save_rows(
        OUTPUT_PATH,
        rows,
    )

    print("\n" + "=" * 80)
    print("TRACE GENERATION COMPLETE")
    print("=" * 80)

    print(
        f"Rows:   {len(rows)}"
    )

    print(
        f"Output: {OUTPUT_PATH}"
    )

    print(
        f"Checkpoint: "
        f"{CHECKPOINT_PATH}"
    )


if __name__ == "__main__":
    main()