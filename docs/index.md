# PyMLKit

I built these implementations to understand the work hidden behind `fit` and `predict`.
The package contains seven algorithms, two optimizers, preprocessing, and metrics.
Its only runtime dependency is NumPy. Scikit-learn is imported only by the benchmark layer,
which the optional API also uses for live reference comparisons.

Every algorithm page links its implementation to a derivation, complexity estimate,
edge-case decisions, and measured benchmark figure. The figures are generated from the
checked-in JSON, not hand-entered performance claims.

Start with [setup](getting-started.md), then [linear regression](algorithms/linear-regression.md).
For visual experiments, run the [application](application.md). For performance interpretation,
read the [benchmark method](benchmarking.md) before comparing numbers.

## Scope decisions

- Logistic regression is binary. KNN, trees, and forests support multiclass classification.
- LinearRegression handles continuous targets. KNN/tree/forest regression variants are not implemented.
- PCA uses covariance eigendecomposition, not SVD. Its `score` is negative reconstruction MSE.
- KMeans uses one seeded random initialization and a documented empty-cluster policy.
- No Naive Bayes, neural network, extra optimizer suite, or hidden sklearn-backed algorithm.

This is a learning and portfolio library with clear limits, not a drop-in production replacement
for Scikit-learn. The API is a local laboratory, not a publicly authenticated inference service.
