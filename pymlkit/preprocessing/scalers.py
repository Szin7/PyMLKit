# Standard: mu_j = mean(X[:, j]), var_j = mean((X[:, j] - mu_j)^2)
#           Z_ij = (X_ij - mu_j) / sqrt(var_j)
# Min-max:  Z_ij = (X_ij - min_j) / (max_j - min_j)
# Fit statistics come only from training data. Replace zero denominators by 1.

import numpy as np

from pymlkit._validation import check_is_fitted, check_X


class StandardScaler:
    """Center each feature and divide by its population standard deviation."""

    def fit(self, X, y=None):
        X = check_X(X)
        mean = X.mean(axis=0)
        var = X.var(axis=0, ddof=0)
        # Repeated decimals can leave a tiny rounding residual in the mean.
        constant = np.all(X == X[0], axis=0)
        mean[constant] = X[0, constant]
        var[constant] = 0.0
        scale = np.sqrt(var)
        scale[scale == 0] = 1.0

        self.mean_ = mean
        self.var_ = var
        self.scale_ = scale
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_", "scale_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class MinMaxScaler:
    """Map the training range of each feature to [0, 1], without clipping."""

    def fit(self, X, y=None):
        X = check_X(X)
        data_min = X.min(axis=0)
        data_max = X.max(axis=0)
        data_range = data_max - data_min

        self.data_min_ = data_min
        self.data_max_ = data_max
        self.data_range_ = data_range
        self.scale_ = 1.0 / np.where(data_range == 0, 1.0, data_range)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "data_min_", "scale_", "n_features_in_")
        X = check_X(X, n_features=self.n_features_in_)
        return (X - self.data_min_) * self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
