# g_t = gradient of the model's loss at theta_t
# Gradient descent: theta_{t+1} = theta_t - lr * g_t
# Momentum: v_{t+1} = beta * v_t + g_t; v_0 = 0
#           theta_{t+1} = theta_t - lr * v_{t+1}
# I use the accumulated-gradient version: no (1 - beta) factor on g_t.

from numbers import Real

import numpy as np


def _finite_scalar(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def _check_step(params, grads):
    if not isinstance(params, dict) or not isinstance(grads, dict) or not params:
        raise ValueError("params and grads must be nonempty dictionaries.")
    if params.keys() != grads.keys():
        raise ValueError("params and grads must have identical keys.")
    checked_params, checked_grads = {}, {}
    for name in params:
        if not isinstance(name, str) or not name:
            raise ValueError("Parameter names must be nonempty strings.")
        p, g = np.asarray(params[name]), np.asarray(grads[name])
        if p.size == 0 or g.size == 0:
            raise ValueError(f"{name}: parameters and gradients must not be empty.")
        if p.dtype.kind not in "iuf" or g.dtype.kind not in "iuf":
            raise ValueError(f"{name}: parameters and gradients must be real numeric.")
        p, g = p.astype(np.float64, copy=False), g.astype(np.float64, copy=False)
        if p.shape != g.shape:
            raise ValueError(
                f"{name}: parameter and gradient shapes must match exactly."
            )
        if not np.isfinite(p).all() or not np.isfinite(g).all():
            raise ValueError(f"{name}: parameters and gradients must be finite.")
        checked_params[name], checked_grads[name] = p, g
    return checked_params, checked_grads


def _update(params, direction, lr):
    # Fail here on overflow instead of letting inf silently reach the next epoch.
    with np.errstate(over="raise", invalid="raise"):
        return {
            name: np.asarray(p - lr * direction[name]) for name, p in params.items()
        }


class GradientDescent:
    def __init__(self, lr=0.01):
        self.lr = _finite_scalar(lr, "lr")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")

    def step(self, params, grads):
        """Return new float64 arrays, leaving parameters and gradients untouched."""
        params, grads = _check_step(params, grads)
        return _update(params, grads, self.lr)

    def reset(self):
        return self


class Momentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr = _finite_scalar(lr, "lr")
        self.beta = _finite_scalar(beta, "beta")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if not 0 <= self.beta < 1:
            raise ValueError("beta must satisfy 0 <= beta < 1.")
        self._velocity = {}

    def step(self, params, grads):
        params, grads = _check_step(params, grads)
        if self._velocity and (
            self._velocity.keys() != params.keys()
            or any(self._velocity[name].shape != p.shape for name, p in params.items())
        ):
            raise ValueError("Parameter layout changed; call reset before a new fit.")

        with np.errstate(over="raise", invalid="raise"):
            velocity = {
                name: np.asarray(self.beta * self._velocity.get(name, 0.0) + g)
                for name, g in grads.items()
            }
        updated = _update(params, velocity, self.lr)
        # Only keep the new history once the whole step succeeds.
        self._velocity = velocity
        return updated

    def reset(self):
        """Forget the previous fit's gradients, keeping lr and beta."""
        self._velocity = {}
        return self
