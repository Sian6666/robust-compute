
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


TRACES = Path("data/traces/hotpotqa_100.csv")
SPLITS = Path("data/splits/hotpotqa_100_split.csv")
EMBEDDINGS = Path("data/traces/hotpotqa_100_embeddings.npz")


def structured_features(df):
    x = pd.DataFrame(index=df.index)

    for field in ["question", "base_answer"]:
        text = df[field].fillna("").astype(str)
        x[f"{field}_chars"] = text.str.len()
        x[f"{field}_words"] = text.str.split().str.len()

    numeric = [
        "base_input_tokens",
        "base_output_tokens",
        "base_latency_ms",
        "base_energy_j",
        "base_avg_power_w",
        "base_peak_memory_mb",
    ]

    for field in numeric:
        x[field] = pd.to_numeric(df[field], errors="coerce")

    return x.to_numpy(dtype=float)


def main():
    df = pd.read_csv(TRACES).merge(
        pd.read_csv(SPLITS),
        on="task_id",
        validate="one_to_one",
    )

    embeddings = np.load(EMBEDDINGS)

    # Align embeddings by task ID, not by row position.
    embedding_ids = embeddings["task_ids"].astype(str)

    assert len(set(embedding_ids)) == len(embedding_ids)

    id_to_index = {
        task_id: i
        for i, task_id in enumerate(embedding_ids)
    }

    assert set(df["task_id"].astype(str)) == set(embedding_ids)

    indices = [
        id_to_index[task_id]
        for task_id in df["task_id"].astype(str)
    ]

    question_emb = embeddings["question_embeddings"][indices]
    answer_emb = embeddings["answer_embeddings"][indices]
    similarity = embeddings["qa_similarity"][indices, None]

    structured = structured_features(df)

    semantic = np.column_stack([
        question_emb,
        answer_emb,
        similarity,
    ])

    configurations = {
        "Structured": structured,
        "Semantic": semantic,
        "Combined": np.column_stack([structured, semantic]),
    }

    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()

    validation = df.loc[val_mask].reset_index(drop=True)

    print("FEATURE COMPARISON")
    print("=" * 70)

    for name, features in configurations.items():
        predictions = {}

        print(f"\n{name} ({features.shape[1]} features)")

        for action in ["reason", "retrieve"]:
            target = f"delta_{action}_f1"

            y_train = df.loc[train_mask, target].to_numpy()
            y_val = df.loc[val_mask, target].to_numpy()

            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                Ridge(alpha=10.0),
            )

            model.fit(features[train_mask], y_train)

            pred = model.predict(features[val_mask])
            predictions[action] = pred

            rho, _ = spearmanr(pred, y_val)

            print(
                f"  {action.upper():8s} "
                f"MAE={mean_absolute_error(y_val, pred):.4f} "
                f"Spearman={rho:+.4f}"
            )

        utility = np.column_stack([
            np.zeros(len(validation)),
            predictions["reason"],
            predictions["retrieve"],
        ])

        selected_indices = utility.argmax(axis=1)

        outcomes = validation[
            ["base_f1", "reason_f1", "retrieve_f1"]
        ].to_numpy()

        achieved = outcomes[
            np.arange(len(validation)),
            selected_indices,
        ]

        action_names = np.array([
            "STOP",
            "REASON",
            "RETRIEVE",
        ])

        selected_actions = action_names[selected_indices]

        print(f"  Routing mean F1: {achieved.mean():.4f}")
        print(
            "  Actions:",
            dict(zip(
                *np.unique(
                    selected_actions,
                    return_counts=True,
                )
            )),
        )

    print("\nVALIDATION REFERENCES")
    print(f"Always STOP:     {validation['base_f1'].mean():.4f}")
    print(f"Always RETRIEVE: {validation['retrieve_f1'].mean():.4f}")
    print(
        "Quality oracle:  "
        f"{validation[['base_f1', 'reason_f1', 'retrieve_f1']].max(axis=1).mean():.4f}"
    )


if __name__ == "__main__":
    main()
