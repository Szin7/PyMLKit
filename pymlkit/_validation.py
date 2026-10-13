from numbers import Integral

import numpy as np


def _check_int(value, name, minimum):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def check_X(X, *, n_features=None):
    """Accept a nonempty, finite matrix of real features."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D with shape (n_samples, n_features).")
    if 0 in X.shape:
        raise ValueError("X must contain at least one sample and one feature.")
    if X.dtype.kind not in "biuf":
        raise ValueError("X must contain real numeric values.")
    X = X.astype(np.float64, copy=False)
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, got {X.shape[1]}.")
    return X


def check_y(y, *, n_samples, numeric=False):
    y = np.asarray(y)
    # Don't flatten (n, 1): I want a mistaken target shape to fail early.
    if y.ndim != 1:
        raise ValueError("y must be 1D with shape (n_samples,).")
    if y.size == 0:
        raise ValueError("y must contain at least one target.")
    if len(y) != n_samples:
        raise ValueError("X and y must contain the same number of samples.")
    if y.dtype.kind not in "biufUS":
        raise ValueError("y must contain real numeric or string labels.")
    if numeric:
        if y.dtype.kind not in "biuf":
            raise ValueError("Regression targets must be real numeric values.")
        y = y.astype(np.float64, copy=False)
    if y.dtype.kind in "biuf" and not np.isfinite(y).all():
        raise ValueError("y must contain only finite values.")
    return y


def check_X_y(X, y, *, numeric=False):
    X = check_X(X)
    y = check_y(y, n_samples=X.shape[0], numeric=numeric)
    return X, y


def check_is_fitted(model, *attributes):
    """Check the learned attributes this particular operation needs."""
    if not attributes:
        raise ValueError("Specify at least one learned attribute to check.")
    if any(getattr(model, name, None) is None for name in attributes):
        raise RuntimeError(f"{type(model).__name__} is not fitted; call fit first.")
