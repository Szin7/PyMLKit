# z = X @ w + b; p = sigmoid(z) = 1 / (1 + exp(-z))
# L = mean(-y*log(p) - (1-y)*log(1-p))
#   = mean(max(z, 0) - y*z + log(1 + exp(-abs(z))))
# dL/dw = X.T @ (p - y) / n; dL/db = mean(p - y)
# Targets are encoded as 0/1; the optimizer receives full-batch gradients.

from copy import deepcopy
from numbers import Integral

import numpy as np

from pymlkit._validation import check_is_fitted, check_X, check_X_y
from pymlkit.base import Estimator
from pymlkit.metrics import accuracy
from pymlkit.optimization import GradientDescent


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    p = np.empty_like(z)
    positive = z >= 0
    # Both branches exponentiate nonpositive values. Underflow to 0 is fine.
    with np.errstate(under="ignore"):
        p[positive] = 1 / (1 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        p[~positive] = exp_z / (1 + exp_z)
    return p


def _logits(X, w, b):
    with np.errstate(over="raise", invalid="raise"):
        z = X @ w + b
    if not np.isfinite(z).all():
        raise FloatingPointError("Nonfinite scores; check feature scaling and lr.")
    return z


def _loss_and_grad(X, y, w, b):
    z = _logits(X, w, b)
    p = _sigmoid(z)
    # I compute BCE from scores, not rounded probabilities: no log(0) or clipping.
    # The sigmoid derivative cancels the BCE denominator, leaving just p - y.
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        losses = np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z)))
        loss = float(np.sum(losses / len(y)))
        r = p - y
        grads = {"w": X.T @ r / len(y), "b": np.asarray(r.mean())}
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
        raise FloatingPointError("Nonfinite loss or gradient; check scaling and lr.")
    return loss, grads


class LogisticRegression(Estimator):
    """Binary logistic regression, trained with full-batch cross-entropy."""

    def __init__(self, n_iters=1000, optimizer=None):
        if (
            isinstance(n_iters, (bool, np.bool_))
            or not isinstance(n_iters, Integral)
            or n_iters < 1
        ):
            raise ValueError("n_iters must be a positive integer.")
        if optimizer is not None and (
            isinstance(optimizer, type)
            or not all(
                callable(getattr(optimizer, name, None)) for name in ("step", "reset")
            )
        ):
            raise ValueError("optimizer must provide step and reset methods.")
        self.n_iters = int(n_iters)
        self.optimizer = optimizer

    def fit(self, X, y, *, callback=None):
        X, y = check_X_y(X, y)
        if y.dtype.kind == "f" and np.any(y != np.floor(y)):
            raise ValueError(
                "Classification requires discrete labels, not probabilities."
            )
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("LogisticRegression requires exactly two classes.")
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable or None.")
        y = encoded.astype(float)
        opt = GradientDescent() if self.optimizer is None else deepcopy(self.optimizer)
        opt.reset()
        params = {"w": np.zeros(X.shape[1]), "b": np.asarray(0.0)}
        loss, grads = _loss_and_grad(X, y, params["w"], params["b"])
        history = [loss]

        for epoch in range(self.n_iters + 1):
            if epoch:
                params = opt.step(params, grads)
                loss, grads = _loss_and_grad(X, y, params["w"], params["b"])
                history.append(loss)
            if callback is not None:
                callback({
                    "epoch": epoch, "loss": loss,
                    "w": params["w"].copy(), "b": float(params["b"]),
                    "classes": classes.copy(),
                })

        self.w_ = params["w"].copy()
        self.b_ = float(params["b"])
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.loss_history_ = history
        self.n_iters_ = self.n_iters
        self.optimizer_ = opt
        return self

    def predict_proba(self, X):
        """Columns follow classes_; column 1 is sigmoid(X @ w_ + b_)."""
        check_is_fitted(self, "w_", "b_", "classes_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        p = _sigmoid(_logits(X, self.w_, self.b_))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return self.classes_[(p >= 0.5).astype(int)]

    def score(self, X, y):
        return accuracy(y, self.predict(X))
