# Preprocessing

## StandardScaler

For each feature, fit population statistics:

$$\mu_j=\frac{1}{n}\sum_i X_{ij},\quad \sigma_j^2=\frac{1}{n}\sum_i(X_{ij}-\mu_j)^2.$$

Transform uses \(Z_{ij}=(X_{ij}-\mu_j)/\sigma_j\). Constant columns use denominator 1,
so training values become zero. A later different value becomes an offset from the constant.
The variance uses `ddof=0`; PCA covariance instead uses `n-1`.

## MinMaxScaler

$$Z_{ij}=\frac{X_{ij}-\min_i X_{ij}}{\max_i X_{ij}-\min_i X_{ij}}.$$

Training extrema map to 0 and 1. Constant ranges use denominator 1. New values are not
clipped; test values outside the training range can transform outside [0,1]. Both scalers
expose `fit`, `transform`, and `fit_transform`, return new arrays, and cost O(nd).

## train_test_split

One shuffled index vector is applied to both arrays. A fraction gives
\(n_{test}=\lceil n f\rceil\); an integer is an exact count. Both sides must be nonempty.
The local `default_rng` doesn't alter NumPy's global RNG. `shuffle=False` reserves the
last rows and preserves order. Outputs are independent copies, taking O(nd+n) time and space.

There is no stratification, group-aware splitting, or time-series validation in V1.
A random row split is not an appropriate evaluation for every data-generating process.
