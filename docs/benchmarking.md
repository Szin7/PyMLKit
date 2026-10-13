# Benchmark method

```bash
python -m pip install -e '.[bench]'
python -m benchmarks.run_all                 # quick: up to 1,200 rows
python -m benchmarks.run_all --profile full  # up to 5,000 rows, 50 trees
python scripts/build_docs_assets.py
```

`--datasets` selects a subset and replaces the report with that run. Use the default command
to regenerate the complete six-dataset report. Every run writes `benchmarks/results/benchmarks.json`,
a Markdown table, and the README section between benchmark markers. Downloads and splits are cached
under ignored `benchmarks/data/`; datasets are not redistributed in the release archive.

## Dataset and task mapping

| Dataset | Comparisons |
|---|---|
| Breast Cancer | Logistic, KNN, tree, forest, PCA |
| Iris | KNN, tree, forest, PCA |
| California Housing | LinearRegression |
| Wine | KNN, tree, forest, PCA |
| Synthetic blobs | KMeans |
| MNIST subset | KNN, tree, forest, PCA; logistic on labels 0/1 only |

All paired implementations receive the exact same stored arrays. A seeded 75/25 row split
is followed by a StandardScaler fitted only on training rows. The JSON records dimensions,
configuration, environment, and a SHA-256 hash of each scaled training pair. MNIST sampling
uses only the official training split; the local held-out subset is not the official MNIST test set.

## Interpret the metrics

Classification uses accuracy. Housing uses RMSE in $100,000 units. KMeans reports the square
root of held-out squared distance per sample, not classification accuracy. PCA reports per-feature
reconstruction RMSE on standardized held-out features. Some PCA configurations keep all available
features; near-zero reconstruction error there is expected, not evidence of compression quality.

Each row gets a fresh spawned Python process with one BLAS thread. Fit time excludes dataset
loading and preprocessing. Prediction time measures `predict`, or `transform` for PCA; scoring
and reconstruction are outside that timer. Memory is the maximum process RSS sampled every 2 ms
from before fit through scoring. The JSON also reports the increase over baseline. Absolute RSS
includes Python, imports, and arrays, and sampling can miss short peaks. This quick report is one
run per row: do not infer a universal speed ranking from tiny timing differences.

## Fairness limits

- Scikit-learn LinearRegression uses a direct least-squares solver; ours iterates batch gradients.
- Scikit-learn logistic regression uses unregularized L-BFGS; ours uses batch GD. Equal iteration
  limits do not mean equal operations or convergence criteria.
- KMeans starts from the exact same sampled centers and uses `n_init=1`. Empty-cluster policies
  and stopping rules still differ.
- PCA compares covariance eigendecomposition against full SVD. Degenerate subspaces may have
  different bases; reconstruction is the meaningful comparison.
- Trees use comparable limits but differ in tie handling, floating-point representation, and
  feature-search fallback. Equal seeds don't produce identical forests across libraries.
- Live race fit times include PyMLKit visualization callbacks and concurrent CPU contention;
  the isolated benchmark table is the appropriate source for timing comparisons.

## Sources

Built-in classification datasets and synthetic blobs use Scikit-learn's dataset utilities.
California Housing normally uses its loader; if Figshare fails, the loader reads the
[original CMU StatLib archive](https://lib.stat.cmu.edu/datasets/houses.zip), verifies its checksum,
and applies the same per-household transformations and target units.
MNIST comes from the [Keras-hosted original NPZ](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz).
The script records unavailable datasets and failed cases explicitly; it never invents scores.
