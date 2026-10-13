# J = sum_i ||x_i - mu_{label_i}||^2
# label_i = argmin_k ||x_i - mu_k||^2
# mu_k = mean(x_i with label_i=k); keep the old center for empty clusters.
# Stop if labels don't change or max_k ||mu_new_k - mu_old_k|| <= tol.

from numbers import Real

import numpy as np

from pymlkit._validation import _check_int, check_is_fitted, check_X
from pymlkit.base import Estimator


def _assign(X, centers):
    distances = np.empty((len(X), len(centers)))
    with np.errstate(over="raise", invalid="raise"):
        for j, center in enumerate(centers):
            distances[:, j] = np.sum((X - center) ** 2, axis=1)
    if not np.isfinite(distances).all():
        raise FloatingPointError("Nonfinite distances; check feature scaling.")
    labels = distances.argmin(axis=1)
    with np.errstate(over="raise", invalid="raise"):
        inertia = float(distances[np.arange(len(X)), labels].sum())
    return labels, inertia


class KMeans(Estimator):
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = _check_int(n_clusters, "n_clusters", 1)
        self.max_iter = _check_int(max_iter, "max_iter", 1)
        if (isinstance(tol, (bool, np.bool_)) or not isinstance(tol, Real)
                or not np.isfinite(tol) or tol < 0):
            raise ValueError("tol must be finite and nonnegative.")
        self.tol = float(tol)
        self.random_state = (
            None if random_state is None
            else _check_int(random_state, "random_state", 0)
        )

    def fit(self, X, y=None, *, callback=None):
        X = check_X(X)
        if self.n_clusters > len(X):
            raise ValueError("n_clusters cannot exceed the number of samples.")
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable or None.")
        rng = np.random.default_rng(self.random_state)
        rows = rng.choice(len(X), self.n_clusters, replace=False)
        centers = X[rows].copy()
        initial_centers = centers.copy()
        labels, inertia = _assign(X, centers)
        history = [inertia]

        def report(epoch):
            if callback is not None:
                callback({"epoch": epoch, "inertia": inertia,
                          "centers": centers.copy(), "labels": labels.copy()})

        report(0)
        converged = False
        for epoch in range(1, self.max_iter + 1):
            updated = centers.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):
                    updated[j] = members.mean(axis=0)
            new_labels, inertia = _assign(X, updated)
            with np.errstate(over="raise", invalid="raise"):
                shift = float(np.sqrt(np.sum((updated - centers) ** 2, axis=1)).max())
            # I compare assignments too: once they stop changing, the next mean
            # update is identical. The distance tolerance is in original feature units.
            converged = np.array_equal(new_labels, labels) or shift <= self.tol
            centers, labels = updated, new_labels
            history.append(inertia)
            report(epoch)
            if converged:
                break
        self.cluster_centers_ = centers
        self.initial_centers_ = initial_centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.inertia_history_ = history
        self.n_iters_ = epoch
        self.converged_ = bool(converged)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        return _assign(X, self.cluster_centers_)[0]

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_.copy()

    def score(self, X, y=None):
        """Negative sum of squared distances; higher is better, with 0 optimal."""
        check_is_fitted(self, "cluster_centers_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        return -_assign(X, self.cluster_centers_)[1]
