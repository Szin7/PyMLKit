# K-nearest neighbors

There is no parameter optimization. Fit stores copied training rows; prediction finds
nearby examples and votes:

$$d^2(x,x_i)=\sum_j(x_j-x_{ij})^2,\quad
P(y=c\mid x)=\frac1k\sum_{i\in N_k(x)}\mathbf1[y_i=c].$$

The square root is unnecessary because squaring preserves nonnegative distance order.
With neighbor labels [a,b,b], probabilities are [1/3,2/3] and the prediction is b.

```python
from pymlkit.neighbors import KNN
model = KNN(n_neighbors=3).fit([[0], [1], [2], [10]], ['a', 'b', 'b', 'c'])
print(model.predict([[1]]))
```

## Choices worth defending

- Uniform voting and Euclidean distance only; this is a classifier.
- Stable full sorting makes equal-distance selection follow training-row order.
- Equal vote totals choose the first sorted class, not the closest tied class.
- Duplicates count as separate observations. A single class is valid.
- Feature scaling is explicit; large numerical units can dominate distance.
- `predict_proba` gives vote fractions, not a claim of calibrated probability.

## Complexity and tests

Fit copies O(nd+n) data and encodes labels in O(n log n). For m queries, prediction
costs O(m(nd+n log n+k+C)), including the C-class output. It processes one query at a time,
using O(nd+n+mC) prediction memory. The simple voting loop is intentionally easy to inspect.

`tests/test_knn.py` checks hand votes, a Euclidean-versus-Manhattan counterexample,
duplicates, ties, copied data, label types, shape validation, and score bounds. There is
no iterative loss or convergence assertion because KNN does not optimize one.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/knn.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
