import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from robustcompute.state.state_builder import StateBuilder
from robustcompute.utility.dataset import (
    build_reason_utility_dataset,
)
from robustcompute.utility.static_model import (
    StaticUtilityModel,
)


TRACE_PATH = (
    "data/traces/"
    "gsm8k_base_performance_100_task.csv"
)


def main():

    traces = pd.read_csv(
        TRACE_PATH
    )

    state_builder = StateBuilder(
        base_max_new_tokens=96,
    )

    X, y = build_reason_utility_dataset(
        traces,
        state_builder,
        feature_mode="combined",
    )

    print("Dataset")
    print("-------")
    print("Samples:", len(y))
    print("Features:", X.shape[1])
    print("REASON helps:", int(y.sum()))
    print(
        "REASON does not help:",
        int(len(y) - y.sum()),
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )
    )

    model = StaticUtilityModel()

    model.fit(
        X_train,
        y_train,
    )

    probabilities = (
        model.predict_probability(
            X_test
        )
    )

    predictions = model.predict(
        X_test,
        threshold=0.5,
    )

    print("\nEvaluation")
    print("----------")

    print(
        "Accuracy:",
        accuracy_score(
            y_test,
            predictions,
        ),
    )

    print(
        "Balanced accuracy:",
        balanced_accuracy_score(
            y_test,
            predictions,
        ),
    )

    print(
        "ROC-AUC:",
        roc_auc_score(
            y_test,
            probabilities,
        ),
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            digits=3,
        )
    )


if __name__ == "__main__":
    main()