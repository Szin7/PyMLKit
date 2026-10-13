# y_pred = X @ w + b; r = y_pred - y
# L(w, b) = (1 / (2n)) * sum_i r_i^2
# dL/dw = X.T @ r / n; dL/db = mean(r)
# The optimizer applies the update; each gradient uses the whole training set.

from copy import deepcopy
from numbers import Integral

import numpy as np

from pymlkit._validation import check_is_fitted, check_X, check_X_y
from pymlkit.base import Estimator
from pymlkit.metrics import r2
from pymlkit.optimization import GradientDescent


def _loss_and_grad(X, y, w, b):
    # I keep the 1/2 in the loss so differentiating r² cancels the factor of 2.
    # X.T sums residual * feature for each weight; bias just gets mean(residual).
    with np.errstate(over="raise", invalid="raise"):
        r = X @ w + b - y
        loss = float(0.5 * np.mean(r**2))
        grads = {"w": X.T @ r / len(y), "b": np.asarray(r.mean())}
    if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
        raise FloatingPointError("Nonfinite loss or gradient; check scaling and lr.")
    return loss, grads


class LinearRegression(Estimator):
    """Batch gradient descent on half-MSE, with a learned bias."""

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
        """Fresh fit; callback gets epoch, loss, w, b at epoch 0 and each update."""
        X, y = check_X_y(X, y, numeric=True)
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable or None.")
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
                })

        self.w_ = params["w"].copy()
        self.b_ = float(params["b"])
        self.n_features_in_ = X.shape[1]
        self.loss_history_ = history
        self.n_iters_ = self.n_iters
        self.optimizer_ = opt
        return self

    def predict(self, X):
        check_is_fitted(self, "w_", "b_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        with np.errstate(over="raise", invalid="raise"):
            y_pred = X @ self.w_ + self.b_
        if not np.isfinite(y_pred).all():
            raise FloatingPointError("Nonfinite predictions; check feature magnitudes.")
        return y_pred

    def score(self, X, y):
        return r2(y, self.predict(X))
