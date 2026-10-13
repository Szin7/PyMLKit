# Gini(S) = 1 - sum_c (n_c / n)^2
# G_split = (n_left / n) * Gini(left) + (n_right / n) * Gini(right)
# Choose the feature/threshold minimizing G_split; send x_j <= threshold left.
# Leaf probabilities are class counts / leaf size; prediction takes argmax.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pymlkit._validation import _check_int, check_is_fitted, check_X, check_X_y
from pymlkit.base import Estimator
from pymlkit.metrics import accuracy


@dataclass
class _Node:
    counts: np.ndarray
    n_samples: int
    impurity: float
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None


def _gini(counts):
    p = counts / counts.sum()
    return float(1 - p @ p)


def _best_split(X, y, n_classes, features, min_samples_leaf):
    n = len(y)
    best, best_impurity = None, np.inf
    total = np.bincount(y, minlength=n_classes)
    for feature in features:
        order = np.argsort(X[:, feature], kind="stable")
        values, labels = X[order, feature], y[order]
        left, right = np.zeros(n_classes, dtype=int), total.copy()
        # I move counts across the boundary instead of rebuilding both label sets.
        # Equal values must stay together; otherwise predict can't reproduce the split.
        for i in range(n - 1):
            left[labels[i]] += 1
            right[labels[i]] -= 1
            n_left, n_right = i + 1, n - i - 1
            if min(n_left, n_right) < min_samples_leaf or values[i] == values[i + 1]:
                continue
            impurity = (n_left * _gini(left) + n_right * _gini(right)) / n
            if impurity < best_impurity - 1e-12:
                # Halve first to avoid overflow for large same-sign endpoints.
                a, b = values[i], values[i + 1]
                threshold = a / 2 + b / 2
                if threshold < a or threshold >= b:
                    threshold = a  # Adjacent floats may have no representable midpoint.
                best = (int(feature), float(threshold), float(impurity))
                best_impurity = impurity
    return best


class DecisionTree(Estimator):
    """Greedy Gini classification tree; max_depth=0 keeps just the root."""

    def __init__(
        self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
        max_features=None, random_state=None,
    ):
        self.max_depth = (
            None if max_depth is None else _check_int(max_depth, "max_depth", 0)
        )
        self.min_samples_split = _check_int(min_samples_split, "min_samples_split", 2)
        self.min_samples_leaf = _check_int(min_samples_leaf, "min_samples_leaf", 1)
        if max_features is None or isinstance(max_features, str):
            if max_features is not None and max_features != "sqrt":
                raise ValueError(
                    "max_features must be None, 'sqrt', or a positive integer."
                )
            self.max_features = max_features
        else:
            self.max_features = _check_int(max_features, "max_features", 1)
        self.random_state = (
            None if random_state is None
            else _check_int(random_state, "random_state", 0)
        )

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if y.dtype.kind == "f" and np.any(y != np.floor(y)):
            raise ValueError("DecisionTree requires discrete class labels.")
        classes, encoded = np.unique(y, return_inverse=True)
        n_features = X.shape[1]
        if self.max_features is None:
            max_features = n_features
        elif self.max_features == "sqrt":
            max_features = max(1, int(np.sqrt(n_features)))
        else:
            max_features = self.max_features
        if max_features > n_features:
            raise ValueError("max_features cannot exceed the number of features.")
        rng = np.random.default_rng(self.random_state)

        def make_node(rows):
            counts = np.bincount(encoded[rows], minlength=len(classes))
            return _Node(counts, len(rows), _gini(counts))

        rows = np.arange(len(X))
        root = make_node(rows)
        stack = [(root, rows, 0)]
        depth_seen, n_leaves = 0, 1
        # Explicit stack keeps lopsided trees from hitting Python's recursion limit.
        while stack:
            node, rows, depth = stack.pop()
            depth_seen = max(depth_seen, depth)
            if (
                np.count_nonzero(node.counts) == 1
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(rows) < self.min_samples_split
                or len(rows) < 2 * self.min_samples_leaf
            ):
                continue
            features = np.arange(n_features)
            if max_features < n_features:
                features = np.sort(rng.choice(n_features, max_features, replace=False))
            split = _best_split(
                X[rows], encoded[rows], len(classes), features, self.min_samples_leaf
            )
            if split is None:
                continue
            feature, threshold, _ = split
            goes_left = X[rows, feature] <= threshold
            left_rows, right_rows = rows[goes_left], rows[~goes_left]
            node.feature, node.threshold = feature, threshold
            node.left, node.right = make_node(left_rows), make_node(right_rows)
            n_leaves += 1
            # Zero-gain splits are allowed: XOR needs one before useful child splits.
            stack.append((node.right, right_rows, depth + 1))
            stack.append((node.left, left_rows, depth + 1))

        self.root_ = root
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.max_features_ = max_features
        self.depth_ = depth_seen
        self.n_leaves_ = n_leaves
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "root_", "classes_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        proba = np.empty((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            node = self.root_
            while node.feature is not None:
                node = node.left if x[node.feature] <= node.threshold else node.right
            proba[i] = node.counts / node.n_samples
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]

    def score(self, X, y):
        return accuracy(y, self.predict(X))
