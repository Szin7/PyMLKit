# Linear regression

I fit a linear prediction with an explicit bias, using full-batch gradients.

$$\hat y=Xw+b,\qquad r=\hat y-y,\qquad L=\frac{1}{2n}\sum_i r_i^2.$$

For weight j, the chain rule gives

$$\frac{\partial L}{\partial w_j}=\frac1n\sum_i r_iX_{ij}.$$

The bias derivative of each residual is 1, so

$$\nabla_w L=X^Tr/n,\qquad \frac{\partial L}{\partial b}=\operatorname{mean}(r).$$

The half in half-MSE cancels the derivative's factor of two. The standalone `mse`
metric has no half factor. A model with zero parameters on X=[1,2], y=[3,5] has
weight gradient -6.5 and bias gradient -4. At lr=0.1 the first update is w=0.65,
b=0.4, and loss drops from 8.5 to 3.673125.

```python
from pymlkit.linear_model import LinearRegression
from pymlkit.optimization import Momentum
model = LinearRegression(n_iters=2000, optimizer=Momentum(lr=0.05))
model.fit([[0], [1], [2], [3]], [1, 3, 5, 7])
print(model.predict([[4]]))
```

## Contract and complexity

`fit/predict/score`; score is R². `w_`, `b_`, `loss_history_`, `n_iters_`, and
`optimizer_` are inspectable. Fit starts from zero and resets a private optimizer
copy. The default optimizer is GD(lr=0.01), with 1000 updates. A callback gets
initial state and every updated parameter snapshot. No automatic scaling,
regularization, early stopping, or normal-equation solver.

For T iterations, n rows, d features: fit O(Tnd), prediction O(md) for m queries.
Working storage beyond the input is O(n+d+T), including loss history. Callback
snapshots retained by the caller consume additional storage.

Tests in `tests/test_linear_regression.py` cover the first update, finite-difference
gradients, both optimizers, collinear features, convergence, and fit-state isolation.
On ill-scaled features, reduce lr or scale explicitly; divergence is surfaced.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/linear-regression.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
