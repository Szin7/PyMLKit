# PyMLKit

[![CI](https://github.com/YOUR_USERNAME/PyMLKit/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/PyMLKit/actions/workflows/ci.yml)

I built PyMLKit to work through the parts of machine learning that an estimator
usually hides: the gradient, the split search, the empty cluster, and the covariance
matrix. The library is Python and NumPy. Every model has a small API and tests
against examples I can calculate by hand.

The application lets me inspect those choices while a model trains. It uses FastAPI
for inference and streamed training events, with a Next.js and Tailwind frontend.
The visual design uses charcoal, copper, sage, and IBM Plex Sans/Mono.

The CI badge is a repository placeholder. Replace `YOUR_USERNAME/PyMLKit` after
pushing this source to your GitHub repository; it doesn't claim a remote CI run.

![PyMLKit playground](docs/assets/screenshots/playground.png)

## What's here

| Package | V1 implementation |
|---|---|
| `linear_model` | LinearRegression and binary LogisticRegression, full-batch gradients |
| `neighbors` | KNN classification, Euclidean distance and uniform voting |
| `tree` | Gini DecisionTree; RandomForest with bootstrap rows and per-node feature sampling |
| `clustering` | KMeans with Lloyd updates and one seeded random initialization |
| `decomposition` | PCA from eigenvectors of the sample covariance matrix |
| `preprocessing` | StandardScaler, MinMaxScaler, seeded train_test_split |
| `metrics` | accuracy, precision, recall, f1, mse, rmse, r2 |
| `optimization` | Swappable GradientDescent and Momentum objects |

There are no sklearn imports inside `pymlkit/`. Reference models and dataset
loaders live in `benchmarks/`; race mode reuses that comparison layer.
The classifiers support multiclass labels except LogisticRegression, which is
binary. Trees and KNN are classification-only in V1.

## Run a model

Python **3.11+**:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

```python
from pymlkit.linear_model import LinearRegression
from pymlkit.optimization import Momentum
from pymlkit.preprocessing import StandardScaler, train_test_split

X = [[0], [1], [2], [3], [4], [5]]
y = [1, 3, 5, 7, 9, 11]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
scaler = StandardScaler().fit(X_train)
model = LinearRegression(n_iters=1000, optimizer=Momentum(lr=0.05))
model.fit(scaler.transform(X_train), y_train)
print(model.predict(scaler.transform(X_test)))
print(model.score(scaler.transform(X_test), y_test))  # R²
```

`X` is a finite 2D real array; `y` is a 1D vector. Learned attributes end in `_`.
I reject missing values and incompatible shapes instead of silently reshaping them.
Fit preprocessing on training rows only. Models don't scale inputs automatically.

Classifiers score accuracy; LinearRegression scores R². KMeans scores negative
inertia, and PCA scores negative reconstruction MSE. Scalers use `transform`, and
PCA uses `transform` / `inverse_transform` instead of target prediction.

## Open the laboratory

Install the optional project tools:

```bash
python -m pip install -e '.[dev,bench,api,docs,examples]'
python -m uvicorn api.main:app --port 8000
```

In a second terminal, using Node.js **24**:

```bash
cd frontend
npm ci
npm run dev
```

Open <http://localhost:3000>. The overview reads the benchmark JSON through the
API. The playground shows actual gradient updates, KMeans assignments, or completed
forest trees. Race mode fits both implementations on the exact same split and
updates their metrics independently. KNN, PCA, a single tree, and ordinary sklearn
fits report start and completion; I don't invent epochs for them.

The demo uses two features to draw a surface. Its scores aren't the full-feature
benchmark scores below. Race timing includes visualization work and concurrent
execution; use the isolated benchmark runner for performance comparisons.

For a production frontend build, run `npm run build` then `npm run start`.
`frontend/.env.example` documents the API proxy setting. The local API keeps at most
12 fitted models in memory; restarting it clears them. See [API notes](docs/application.md)
for endpoints, streaming events, and cancellation behavior.

## Measured benchmarks

I ran the **quick profile**, seed 42: a 75/25 split, at most 1,200 rows per dataset,
and 15 trees per forest. Each row runs in its own process with one BLAS thread.
Every pair receives the same split and training-fitted scaling. Classification
uses accuracy, regression uses RMSE, and unsupervised models use held-out
cluster/reconstruction RMSE. Housing targets are in $100,000 units.

These are single runs, not a statistical speed ranking. Peak RSS includes the
interpreter and imports, is sampled every 2 ms, and can miss short peaks. JSON also
records peak/delta RSS, parameters, versions, shapes, and split fingerprints.

<!-- BENCHMARKS:START -->
| Dataset | Model | Implementation | Metric | Value | Fit (s) | Predict (s) | Peak RSS (MiB) |
|---|---|---|---|---:|---:|---:|---:|
| breast_cancer | knn | pymlkit | accuracy | 0.9510 | 0.0002 | 0.00705 | 127.8 |
| breast_cancer | knn | sklearn | accuracy | 0.9510 | 0.0007 | 0.00169 | 128.1 |
| breast_cancer | decision_tree | pymlkit | accuracy | 0.8951 | 0.3667 | 0.00033 | 127.7 |
| breast_cancer | decision_tree | sklearn | accuracy | 0.8951 | 0.0052 | 0.00015 | 128.0 |
| breast_cancer | random_forest | pymlkit | accuracy | 0.9650 | 0.6736 | 0.00446 | 128.2 |
| breast_cancer | random_forest | sklearn | accuracy | 0.9580 | 0.0190 | 0.00085 | 128.1 |
| breast_cancer | pca | pymlkit | reconstruction_rmse | 0.2416 | 0.0006 | 0.00003 | 127.9 |
| breast_cancer | pca | sklearn | reconstruction_rmse | 0.2416 | 0.0012 | 0.00012 | 128.0 |
| breast_cancer | logistic_regression | pymlkit | accuracy | 1.0000 | 0.0837 | 0.00014 | 127.7 |
| breast_cancer | logistic_regression | sklearn | accuracy | 0.9720 | 0.0057 | 0.00012 | 128.1 |
| iris | knn | pymlkit | accuracy | 0.9474 | 0.0002 | 0.00069 | 127.4 |
| iris | knn | sklearn | accuracy | 0.9474 | 0.0006 | 0.00156 | 127.7 |
| iris | decision_tree | pymlkit | accuracy | 0.9737 | 0.0039 | 0.00011 | 127.4 |
| iris | decision_tree | sklearn | accuracy | 0.9737 | 0.0012 | 0.00013 | 127.7 |
| iris | random_forest | pymlkit | accuracy | 0.9737 | 0.0285 | 0.00131 | 127.6 |
| iris | random_forest | sklearn | accuracy | 0.9474 | 0.0128 | 0.00089 | 127.8 |
| iris | pca | pymlkit | reconstruction_rmse | 0.0000 | 0.0003 | 0.00003 | 127.5 |
| iris | pca | sklearn | reconstruction_rmse | 0.0000 | 0.0007 | 0.00012 | 127.6 |
| california_housing | linear_regression | pymlkit | rmse | 0.7187 | 0.0503 | 0.00004 | 127.4 |
| california_housing | linear_regression | sklearn | rmse | 0.7283 | 0.0012 | 0.00013 | 127.7 |
| wine | knn | pymlkit | accuracy | 1.0000 | 0.0001 | 0.00093 | 127.4 |
| wine | knn | sklearn | accuracy | 1.0000 | 0.0006 | 0.00123 | 127.7 |
| wine | decision_tree | pymlkit | accuracy | 0.9111 | 0.0240 | 0.00014 | 127.4 |
| wine | decision_tree | sklearn | accuracy | 0.9111 | 0.0014 | 0.00012 | 127.7 |
| wine | random_forest | pymlkit | accuracy | 0.9556 | 0.0856 | 0.00152 | 127.6 |
| wine | random_forest | sklearn | accuracy | 0.9778 | 0.0132 | 0.00078 | 127.8 |
| wine | pca | pymlkit | reconstruction_rmse | 0.2071 | 0.0004 | 0.00003 | 127.6 |
| wine | pca | sklearn | reconstruction_rmse | 0.2071 | 0.0008 | 0.00012 | 127.6 |
| blobs | kmeans | pymlkit | cluster_rmse | 0.2003 | 0.0026 | 0.00006 | 127.4 |
| blobs | kmeans | sklearn | cluster_rmse | 0.2003 | 0.0021 | 0.00017 | 127.6 |
| mnist | knn | pymlkit | accuracy | 0.8033 | 0.0012 | 0.18059 | 145.5 |
| mnist | knn | sklearn | accuracy | 0.8033 | 0.0009 | 0.01213 | 136.7 |
| mnist | decision_tree | pymlkit | accuracy | 0.6100 | 7.4035 | 0.00090 | 143.0 |
| mnist | decision_tree | sklearn | accuracy | 0.6333 | 0.0758 | 0.00048 | 137.4 |
| mnist | random_forest | pymlkit | accuracy | 0.8200 | 3.6710 | 0.01269 | 151.7 |
| mnist | random_forest | sklearn | accuracy | 0.8667 | 0.0436 | 0.00150 | 138.1 |
| mnist | pca | pymlkit | reconstruction_rmse | 0.9034 | 0.0787 | 0.00067 | 162.2 |
| mnist | pca | sklearn | reconstruction_rmse | 0.9034 | 0.1583 | 0.00057 | 162.2 |
| mnist_0_vs_1 | logistic_regression | pymlkit | accuracy | 1.0000 | 0.1602 | 0.00011 | 129.4 |
| mnist_0_vs_1 | logistic_regression | sklearn | accuracy | 1.0000 | 0.0045 | 0.00015 | 129.9 |
<!-- BENCHMARKS:END -->

KNN makes the same predictions here but spends much longer sorting neighbors on
MNIST. PCA's reconstruction errors agree closely with sklearn's SVD implementation.
My tree split search is the clearest performance bottleneck: readable Python loops
cost seconds where sklearn takes milliseconds. The forest also scores lower on
MNIST in this run. A perfect small held-out score isn't evidence of general
superiority; finite training, sampling, and solver differences all matter.

The runner pairs models with compatible tasks: Housing for regression, blobs for
KMeans, and classification datasets for classifiers and PCA. Binary logistic
regression uses Breast Cancer and the 0-vs-1 portion of the MNIST subset. Iris PCA
retains all four components under this profile, so near-zero reconstruction error
checks reconstruction rather than useful compression.

```bash
python -m benchmarks.run_all --quick
# Larger sample cap and more trees:
python -m benchmarks.run_all
python scripts/build_docs_assets.py
```

A run updates this table and `benchmarks/results/benchmarks.json`; the frontend
reads that file live. California Housing and MNIST are downloaded on first use and
cached under ignored `benchmarks/data/`. Download or training failures are recorded
explicitly. Sources, comparison settings, and limits are in
[the benchmark notes](docs/benchmarking.md).

## Check the work

```bash
python -m pytest tests api/tests
python -m ruff check .
python scripts/run_notebooks.py
python -m mkdocs build --strict
cd frontend
npm run lint
npm run build
```

Tests cover hand-computable outputs, shape errors, fitted-state behavior,
reproducibility, numerical corner cases, and score definitions. Iterative models
also have convergence checks. KNN, PCA, and trees get algorithm-specific checks
rather than a made-up decreasing training loss.

There is one notebook per model in `examples/`, with small NumPy-generated datasets.
The [documentation](docs/index.md) includes the derivations, complexity, and charts
built from the measured JSON. If a sandbox cannot open Jupyter kernel sockets,
`python scripts/run_notebooks.py --in-process` executes the same cells through
IPython with captured outputs; the default uses separate notebook kernels.

GitHub Actions runs Python tests/Ruff and frontend lint/build on pushes and pull
requests. The Pages workflow builds and deploys the Material documentation on
`main`. After creating the repository, select **GitHub Actions** as the Pages source.
No hosted site or GitHub run is claimed by this source bundle.

## Review order

[The 24-commit review plan](docs/commit-plan.md) lists small changes and their files.
It's a suggested staging sequence, not manufactured commit history. I would review
the gradient derivations first, then the Gini sweep, covariance eigendecomposition,
and KMeans convergence before changing those implementations.

## What I'd add next

I'd first repeat the benchmarks across seeds, profile the split search, and measure
whether a better neighbor selection routine helps enough to justify the complexity.
Stratified splitting and better KMeans initialization would address concrete limits
in these experiments. They're proposals for a later version, not hidden V1 features.

[MIT license](LICENSE). Vendored KaTeX assets retain their own license.
