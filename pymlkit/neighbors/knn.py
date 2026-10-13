# d(x, x_i)^2 = sum_j (x_j - x_ij)^2
# N_k(x) = indices of the k smallest distances
# P(y=c | x) = (1/k) * sum_{i in N_k(x)} 1[y_i = c]
# predict(x) = class with the most votes; no iterative loss or gradients.

from numbers import Integral

import numpy as np

from pymlkit._validation import check_is_fitted, check_X, check_X_y
from pymlkit.base import Estimator
from pymlkit.metrics import accuracy


class KNN(Estimator):
    """Brute-force classification with Euclidean distance and uniform votes."""

    def __init__(self, n_neighbors=5):
        if (
            isinstance(n_neighbors, (bool, np.bool_))
            or not isinstance(n_neighbors, Integral)
            or n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer.")
        self.n_neighbors = int(n_neighbors)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.n_neighbors > len(X):
            raise ValueError(
                "n_neighbors cannot exceed the number of training samples."
            )
        if y.dtype.kind == "f" and np.any(y != np.floor(y)):
            raise ValueError(
                "KNN requires discrete class labels, not continuous targets."
            )
        classes, encoded = np.unique(y, return_inverse=True)
        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        self._y_encoded = encoded
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.n_neighbors_ = self.n_neighbors
        return self

    def predict_proba(self, X):
        """Return neighbor vote fractions, with columns in classes_ order."""
        check_is_fitted(
            self, "X_train_", "classes_", "n_features_in_", "n_neighbors_"
        )
        X = check_X(X, n_features=self.n_features_in_)
        proba = np.zeros((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            # One query at a time avoids allocating a query x train x feature tensor.
            with np.errstate(over="raise", invalid="raise"):
                distances = np.sum((self.X_train_ - x) ** 2, axis=1)
            if not np.isfinite(distances).all():
                raise FloatingPointError("Nonfinite distances; check feature scaling.")
            # Squaring preserves distance order. Stable sort breaks ties by row order.
            neighbors = np.argsort(distances, kind="stable")[:self.n_neighbors_]
            for j in neighbors:
                # np.bincount could replace this loop if prediction becomes too slow.
                proba[i, self._y_encoded[j]] += 1
        return proba / self.n_neighbors_

    def predict(self, X):
        proba = self.predict_proba(X)
        # argmax picks the first sorted class when vote counts tie.
        return self.classes_[proba.argmax(axis=1)]

    def score(self, X, y):
        return accuracy(y, self.predict(X))
