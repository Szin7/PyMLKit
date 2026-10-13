# Each tree sees n rows sampled with replacement and random features per split.
# P(y=c | x) = (1/T) sum_t P_t(y=c | x); absent tree classes contribute zero.
# predict(x) = argmax_c P(y=c | x).

from copy import deepcopy

import numpy as np

from pymlkit._validation import _check_int, check_is_fitted, check_X, check_X_y
from pymlkit.base import Estimator
from pymlkit.metrics import accuracy
from pymlkit.tree.decision_tree import DecisionTree


class RandomForest(Estimator):
    def __init__(
        self, n_estimators=25, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, max_features="sqrt", random_state=None,
    ):
        self.n_estimators = _check_int(n_estimators, "n_estimators", 1)
        # Reuse the tree's parameter checks without introducing another base class.
        tree = DecisionTree(
            max_depth, min_samples_split, min_samples_leaf, max_features, random_state
        )
        self.max_depth = tree.max_depth
        self.min_samples_split = tree.min_samples_split
        self.min_samples_leaf = tree.min_samples_leaf
        self.max_features = tree.max_features
        self.random_state = tree.random_state

    def fit(self, X, y, *, callback=None):
        X, y = check_X_y(X, y)
        if y.dtype.kind == "f" and np.any(y != np.floor(y)):
            raise ValueError("RandomForest requires discrete class labels.")
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable or None.")
        rng = np.random.default_rng(self.random_state)
        estimators, samples = [], []
        classes = np.unique(y)
        for i in range(self.n_estimators):
            rows = rng.integers(0, len(X), size=len(X))
            seed = int(rng.integers(0, np.iinfo(np.int32).max))
            tree = DecisionTree(
                self.max_depth, self.min_samples_split, self.min_samples_leaf,
                self.max_features, seed,
            ).fit(X[rows], y[rows])
            estimators.append(tree)
            samples.append(rows)
            if callback is not None:
                callback({"tree": i + 1, "n_estimators": self.n_estimators,
                          "estimator": deepcopy(tree), "classes": classes.copy()})
        self.estimators_ = estimators
        self.estimators_samples_ = samples
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_", "classes_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        proba = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            proba[:, columns] += tree.predict_proba(X)
        return proba / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]

    def score(self, X, y):
        return accuracy(y, self.predict(X))
