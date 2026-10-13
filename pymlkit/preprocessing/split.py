# For a fraction f: n_test = ceil(n * f), n_train = n - n_test.
# Shuffle one index vector, then apply its two slices to both X and y.

import math
from numbers import Integral, Real

import numpy as np

from pymlkit._validation import check_X_y


def train_test_split(X, y, *, test_size=0.25, random_state=None, shuffle=True):
    """Return X_train, X_test, y_train, y_test as independent arrays.

    test_size is a count or a fraction rounded up. With shuffle=False, the
    last rows become the test set. No stratification in this version.
    """
    X, y = check_X_y(X, y)
    n = X.shape[0]
    if isinstance(test_size, (bool, np.bool_)):
        raise ValueError("test_size must be an integer count or a fraction, not bool.")
    if isinstance(test_size, Integral):
        n_test = int(test_size)
    elif isinstance(test_size, Real):
        if not np.isfinite(test_size) or not 0 < test_size < 1:
            raise ValueError("A fractional test_size must be between 0 and 1.")
        n_test = math.ceil(n * test_size)
    else:
        raise ValueError("test_size must be an integer count or a fraction.")
    if not 1 <= n_test < n:
        raise ValueError(
            "The split must leave at least one training and one test sample."
        )

    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be a boolean.")
    if random_state is not None:
        if (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
            or random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")
        random_state = int(random_state)

    indices = np.arange(n)
    if shuffle:
        # A local generator keeps this split from changing other random draws.
        np.random.default_rng(random_state).shuffle(indices)
    n_train = n - n_test
    train, test = indices[:n_train], indices[n_train:]
    return X[train], X[test], y[train], y[test]
