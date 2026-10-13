# Principal component analysis

I center the training data and form its sample covariance:

$$X_c=X-\mu,\qquad C=\frac{X_c^TX_c}{n-1}.$$

For a unit projection direction v, projected sample variance is vᵀCv. Maximize this subject
to vᵀv=1. The Lagrangian is

$$\mathcal L(v,\lambda)=v^TCv-\lambda(v^Tv-1).$$

Setting its derivative to zero gives 2Cv-2lambda v=0, hence

$$Cv=\lambda v.$$

Thus the leading eigenvector maximizes variance. Repeating with orthogonality constraints
selects the next eigenvectors. Eigenvalues give variances; their ratios to the total give
explained-variance fractions.

$$Z=X_cV_k,\qquad \hat X=ZV_k^T+\mu.$$

For rows [-1,-1], [0,0], [1,1], covariance is [[1,1],[1,1]]. The leading unit vector is
[1,1]/sqrt(2) with eigenvalue 2; one component reconstructs the data exactly.

```python
from pymlkit.decomposition import PCA
model = PCA(n_components=1).fit([[-1,-1], [0,0], [1,1]])
Z = model.transform([[2,2]])
print(model.inverse_transform(Z))
```

## Numerical and API decisions

`np.linalg.eigh` is appropriate for symmetric covariance. I sort its eigenvalues descending,
clip tiny negative roundoff to zero, and fix each vector's sign by its largest-magnitude entry.
Repeated eigenvalues still permit different orthogonal bases: compare reconstruction/subspaces,
not raw vector equality. Covariance formation squares the condition number; this is less stable
than direct SVD on poorly conditioned data, an explicit tradeoff of the requested implementation.

At least two rows are needed. n_components defaults to min(n,d) and cannot exceed it.
Constant data has zero variance ratios. No whitening or automatic feature scaling is implemented.
`fit/transform/fit_transform/inverse_transform` expose projection and reconstruction. `score`
is negative reconstruction MSE, explicitly different from sklearn PCA's probabilistic score.

Fit costs O(nd²+d³), and storage is O(nd+d²) during fitting. Transform costs O(mdk),
returning O(mk) data; reconstruction costs O(mkd). Tests check a hand eigenpair, orthogonality,
variance ordering, increasing reconstruction quality, constant/wide data, and validation.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/pca.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
