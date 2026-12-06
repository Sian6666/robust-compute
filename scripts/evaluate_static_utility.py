from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

from robustcompute.utility.static_model import (
    StaticUtilityModel,
)
from sklearn.ensemble import HistGradientBoostingClassifier

STATE_PATH = Path(
    "data/states/gsm8k_500_states.npz"
)


def evaluate_representation(
    name,
    X,
    y,
    splits,
):
    train_mask = splits == "train"
    validation_mask = splits == "validation"

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[validation_mask]
    y_val = y[validation_mask]

    model = StaticUtilityModel()

    model.fit(
        X_train,
        y_train,
    )

    probabilities = (
        model.predict_probability(X_val)
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_val,
            predictions,
        )
    )

    auc = roc_auc_score(
        y_val,
        probabilities,
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(
        f"Train samples:      {len(X_train)}"
    )

    print(
        f"Validation samples: {len(X_val)}"
    )

    print(
        f"Features:           {X.shape[1]}"
    )

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Balanced accuracy:  "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"ROC-AUC:            {auc:.4f}"
    )

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "name": name,
        "model": model,
        "probabilities": probabilities,
        "y_validation": y_val,
        "validation_mask": validation_mask,
        "roc_auc": auc,
        "balanced_accuracy": balanced_accuracy,
    }

def evaluate_nonlinear_structured(
    X,
    y,
    splits,
):
    train_mask = splits == "train"
    validation_mask = splits == "validation"

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[validation_mask]
    y_val = y[validation_mask]

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=42,
    )

    model.fit(
        X_train,
        y_train,
    )

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_val,
            predictions,
        )
    )

    auc = roc_auc_score(
        y_val,
        probabilities,
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
    )

    print("\n" + "=" * 60)
    print("NONLINEAR STRUCTURED")
    print("=" * 60)

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Balanced accuracy:  "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"ROC-AUC:            {auc:.4f}"
    )

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "name": "NONLINEAR STRUCTURED",
        "model": model,
        "probabilities": probabilities,
        "y_validation": y_val,
        "validation_mask": validation_mask,
        "roc_auc": auc,
        "balanced_accuracy": balanced_accuracy,
    }

def main():

    data = np.load(
        STATE_PATH,
        allow_pickle=False,
    )

    structured = data["structured"]
    embeddings = data["embeddings"]
    combined = data["combined"]

    labels = data["labels"]
    splits = data["splits"]

    print(
        "Test samples present but NOT used:",
        int(np.sum(splits == "test")),
    )

    results = []

    results.append(
        evaluate_representation(
            "STRUCTURED",
            structured,
            labels,
            splits,
        )
    )

    results.append(
        evaluate_representation(
            "EMBEDDING",
            embeddings,
            labels,
            splits,
        )
    )

    results.append(
        evaluate_representation(
            "COMBINED",
            combined,
            labels,
            splits,
        )
    )

    results.append(
        evaluate_nonlinear_structured(
            structured,
            labels,
            splits,
        )
    )

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    for result in results:
        print(
            f"{result['name']:<12} "
            f"AUC={result['roc_auc']:.4f}  "
            f"BalancedAcc="
            f"{result['balanced_accuracy']:.4f}"
        )

if __name__ == "__main__":
    main()