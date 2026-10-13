# KMeans

The objective is within-cluster squared distance:

$$J=\sum_i\|x_i-\mu_{c_i}\|^2.$$

For fixed centers, each point independently minimizes its contribution by choosing its nearest
center. For fixed assignments, differentiate the contribution of cluster k:

$$\frac{\partial J_k}{\partial\mu_k}=2\sum_{i:c_i=k}(\mu_k-x_i)=0
\quad\Rightarrow\quad \mu_k=\frac1{n_k}\sum_{i:c_i=k}x_i.$$

Alternating these steps cannot increase the exact objective. It finds a local solution, not
necessarily the global optimum. Initialization therefore matters.

```python
from pymlkit.clustering import KMeans
model = KMeans(n_clusters=2, random_state=1).fit([[0,0], [0,2], [10,0], [10,2]])
print(model.cluster_centers_, model.inertia_)
```

## Convergence and edge cases

V1 uses one seeded random selection of training rows without replacement. It stops when
assignments stop changing or the largest Euclidean center shift is <=tol (default 1e-4),
with max_iter=300. That tolerance is in the input's feature units. Empty clusters retain their
old centers. Duplicate data can therefore leave unused centers, which is allowed and documented.
Tied distances pick the lowest center index.

`inertia_history_` includes initial inertia. The final labels and inertia are recomputed from
the final centers, even at the iteration limit. With a loose tolerance or iteration limit,
final centers need not equal the means of the final assignments. `converged_` reports whether
the stopping criterion triggered. Callbacks contain copied centers and assignments.

`predict` returns cluster indices, `fit_predict` returns training labels, and `score` is negative
sum of squared distances. Cluster IDs have no intrinsic relationship to known class labels.

Fit is O(Tnkd); prediction O(mkd). Distance work uses O(nk+nd), centers O(kd), and history O(T).
Tests cover means/inertia by hand, nonincreasing objectives, empty clusters, deterministic fits,
iteration limits, callbacks, invalid shapes, and nonpositive score bounds.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/kmeans.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
