# X_c = X - mean(X); C = X_c.T @ X_c / (n - 1)
# C v_j = lambda_j v_j; sort lambda_j descending and keep k eigenvectors.
# Z = X_c @ V_k; reconstructed_X = Z @ V_k.T + mean(X)

import numpy as np

from pymlkit._validation import _check_int, check_is_fitted, check_X


class PCA:
    """Principal components from the symmetric sample covariance matrix."""

    def __init__(self, n_components=None):
        self.n_components = (
            None if n_components is None
            else _check_int(n_components, "n_components", 1)
        )

    def fit(self, X, y=None):
        X = check_X(X)
        if len(X) < 2:
            raise ValueError("PCA requires at least two samples.")
        k = min(X.shape) if self.n_components is None else self.n_components
        if k > min(X.shape):
            raise ValueError("n_components cannot exceed min(n_samples, n_features).")
        with np.errstate(over="raise", invalid="raise"):
            mean = X.mean(axis=0)
            constant = np.all(X == X[0], axis=0)
            mean[constant] = X[0, constant]
            centered = X - mean
            covariance = centered.T @ centered / (len(X) - 1)
        if not np.isfinite(covariance).all():
            raise FloatingPointError("Nonfinite covariance; check feature scaling.")
        # Covariance is symmetric, so eigh gives real eigenvalues and orthogonal
        # vectors. I sort them myself: eigh returns the smallest eigenvalue first.
        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)[::-1]
        # Roundoff can make a zero slightly negative.
        values = np.maximum(values[order], 0)
        components = vectors[:, order[:k]].T.copy()
        # A vector and its negative describe the same axis; fix signs for repeatability.
        pivots = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(k), pivots])
        components *= signs[:, None]
        total = values.sum()
        self.mean_ = mean
        self.components_ = components
        self.explained_variance_ = values[:k].copy()
        self.explained_variance_ratio_ = (
            values[:k] / total if total > 0 else np.zeros(k)
        )
        self.n_components_ = k
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_", "components_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        with np.errstate(over="raise", invalid="raise"):
            Z = (X - self.mean_) @ self.components_.T
        if not np.isfinite(Z).all():
            raise FloatingPointError("Nonfinite projection; check feature magnitudes.")
        return Z

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, Z):
        check_is_fitted(self, "mean_", "components_", "n_components_")
        Z = check_X(Z, n_features=self.n_components_)
        with np.errstate(over="raise", invalid="raise"):
            X = Z @ self.components_ + self.mean_
        if not np.isfinite(X).all():
            raise FloatingPointError("Nonfinite reconstruction.")
        return X

    def score(self, X, y=None):
        """Negative reconstruction MSE, not sklearn PCA's log-likelihood score."""
        reconstructed = self.inverse_transform(self.transform(X))
        X = check_X(X, n_features=self.n_features_in_)
        with np.errstate(over="raise", invalid="raise"):
            return -float(np.mean((X - reconstructed) ** 2))
