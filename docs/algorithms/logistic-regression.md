# Logistic regression

The linear score becomes a probability through sigmoid:

$$z=Xw+b,\quad p=\sigma(z)=\frac{1}{1+e^{-z}}.$$

Binary cross-entropy is the negative log-likelihood of Bernoulli targets:

$$L=-\frac1n\sum_i\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].$$

For one observation, differentiate the loss with respect to p, then multiply by
the sigmoid derivative:

$$\frac{\partial\ell}{\partial p}=\frac{p-y}{p(1-p)},\quad
\frac{\partial p}{\partial z}=p(1-p),\quad
\frac{\partial\ell}{\partial z}=p-y.$$

Thus the batch gradients are

$$\nabla_w L=X^T(p-y)/n,\quad \frac{\partial L}{\partial b}=\operatorname{mean}(p-y).$$

I calculate the same loss using logits:

$$\ell_i=\max(z_i,0)-y_i z_i+\log(1+e^{-|z_i|}).$$

This avoids log(0). Sigmoid evaluates exp(-z) for nonnegative z and exp(z) otherwise;
underflow to zero is harmless. There is no probability clipping that changes the loss.

```python
from pymlkit.linear_model import LogisticRegression
model = LogisticRegression().fit([[-2], [-1], [1], [2]], ['a', 'a', 'b', 'b'])
print(model.predict_proba([[0]]))
```

## Contract and complexity

Exactly two discrete classes are required. Sorted `classes_` maps the two probability
columns back to labels. `predict` selects column 1 at p>=0.5; `score` is accuracy.
Fit, optimizer, iteration defaults, and snapshot semantics match LinearRegression.
The model is unregularized. On separable data there need not be a finite loss-minimizing
weight vector, even though training accuracy can reach 1 quickly.

Fit O(Tnd), prediction O(md); working storage O(n+d+T) excluding input and retained callbacks.
`tests/test_logistic_regression.py` checks analytical gradients, label mapping, extreme
scores, convergence, and callback isolation. Multiclass targets are deliberately rejected.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/logistic-regression.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
