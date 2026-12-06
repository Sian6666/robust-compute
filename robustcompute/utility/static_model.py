from __future__ import annotations

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class StaticUtilityModel:
    """
    Static estimator for the probability that REASON will
    provide positive marginal quality over BASE.

        y = 1  if delta_reason > 0
        y = 0  otherwise

    This is intentionally a simple baseline. It does not
    adapt online and does not yet model distribution shift.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 2000,
        random_state: int = 42,
    ):
        self.model = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=C,
                        max_iter=max_iter,
                        random_state=random_state,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

        self._is_fitted = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "StaticUtilityModel":

        X = np.asarray(
            X,
            dtype=np.float32,
        )

        y = np.asarray(
            y,
            dtype=np.int64,
        )

        if X.ndim != 2:
            raise ValueError(
                f"X must be 2D, got shape {X.shape}"
            )

        if y.ndim != 1:
            raise ValueError(
                f"y must be 1D, got shape {y.shape}"
            )

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same "
                "number of samples."
            )

        if len(np.unique(y)) < 2:
            raise ValueError(
                "Training data must contain both "
                "positive and negative examples."
            )

        self.model.fit(
            X,
            y,
        )

        self._is_fitted = True

        return self

    def predict_probability(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate:

            P(delta_reason > 0 | x)
        """

        self._check_fitted()

        X = self._prepare_X(X)

        return self.model.predict_proba(X)[:, 1]

    def predict(
        self,
        X: np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Return:

            1 -> choose REASON
            0 -> choose STOP

        For now threshold=0.5 is only a classification
        baseline. Later routing will use expected utility
        and explicit resource costs instead.
        """

        probabilities = self.predict_probability(X)

        return (
            probabilities >= threshold
        ).astype(np.int64)

    def _prepare_X(
        self,
        X: np.ndarray,
    ) -> np.ndarray:

        X = np.asarray(
            X,
            dtype=np.float32,
        )

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError(
                f"X must be 1D or 2D, got {X.shape}"
            )

        return X

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "StaticUtilityModel has not been fitted."
            )