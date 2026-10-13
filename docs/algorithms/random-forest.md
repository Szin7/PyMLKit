# Random forest

I reuse DecisionTree without copying its split logic. Each of T trees sees n row indices
sampled independently with replacement. A row is absent from one bootstrap with probability

$$P(\text{absent})=(1-1/n)^n\approx e^{-1}.$$

Feature subsampling happens inside each tree at every eligible node. Both sources of
randomness encourage diverse trees. Averaging helps when their errors are not perfectly correlated:
for equally variable predictions with pairwise correlation rho,

$$\operatorname{Var}(\bar f)=\rho\sigma^2+\frac{1-\rho}{T}\sigma^2.$$

This identity explains the motivation, not a promise about classification accuracy.

$$P(y=c\mid x)=\frac1T\sum_{t=1}^T P_t(y=c\mid x).$$

A bootstrap may omit a class. I align each tree's local class columns with the forest's global
`classes_` and add zero for missing classes before averaging. Predict selects the maximum average
probability, breaking ties by sorted class order. This is not necessarily the same as majority
voting over hard tree predictions.

```python
from pymlkit.tree import RandomForest
model = RandomForest(n_estimators=20, max_depth=5, random_state=42)
model.fit([[0], [1], [2], [8], [9], [10]], [0,0,0,1,1,1])
print(model.predict_proba([[1], [9]]))
```

## Contract, complexity, and tests

Default T=25, max_features='sqrt'; tree depth/sample limits pass through unchanged. Training
is serial. Each fit recreates trees from a local seeded generator. `estimators_` and
`estimators_samples_` expose fitted trees and bootstrap indices. A callback fires once per
completed tree with a copied estimator, enabling honest progress in the playground.

Fit cost sums the T tree fits. Stored memory sums their nodes plus O(Tn) retained bootstrap
indices. Prediction sums each tree's path costs and class aggregation; output uses O(mC).
No out-of-bag score, parallel fitting, regression mode, or feature-importance shortcut is added.

Tests compare hand-aligned probability averages, require actual replacement sampling, check
missing classes, and verify reproducibility, score bounds, input validation, and callback isolation.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/random-forest.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
