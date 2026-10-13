# Suggested review and commit sequence

These are suggested commits for reviewing the finished work, not a claim about an
existing Git history. Commit only changes you've inspected and can explain. I would
keep real dates and authorship rather than manufacture a development timeline.

| # | Message | Files to stage |
|---|---|---|
| 1 | `chore: start the NumPy package and pytest setup` | `pyproject.toml`, `.gitignore`, `pymlkit/__init__.py`, `tests/conftest.py` |
| 2 | `feat: define estimator and array validation contracts` | `pymlkit/base.py`, `pymlkit/_validation.py`, `tests/test_base.py`, `tests/test_validation.py` |
| 3 | `feat: add classification and regression metrics` | `pymlkit/metrics/`, `tests/test_metrics.py` |
| 4 | `feat: fit scalers without leaking test statistics` | `pymlkit/preprocessing/scalers.py`, `pymlkit/preprocessing/__init__.py`, `tests/test_scalers.py` |
| 5 | `feat: add seeded train test splitting` | `pymlkit/preprocessing/split.py`, `tests/test_split.py` |
| 6 | `feat: implement gradient descent and momentum objects` | `pymlkit/optimization/`, `tests/test_optimizers.py` |
| 7 | `feat: fit linear regression with batch gradients` | `pymlkit/linear_model/linear_regression.py`, `pymlkit/linear_model/__init__.py`, `tests/test_linear_regression.py` |
| 8 | `feat: add stable binary logistic regression` | `pymlkit/linear_model/logistic_regression.py`, `tests/test_logistic_regression.py` |
| 9 | `feat: implement nearest neighbor voting and tie rules` | `pymlkit/neighbors/`, `tests/test_knn.py` |
| 10 | `feat: grow classification trees with weighted Gini splits` | `pymlkit/tree/decision_tree.py`, `pymlkit/tree/__init__.py`, `tests/test_decision_tree.py` |
| 11 | `feat: bag trees and align forest probabilities` | `pymlkit/tree/random_forest.py`, `tests/test_random_forest.py` |
| 12 | `feat: cluster with Lloyd updates and inspect convergence` | `pymlkit/clustering/`, `tests/test_kmeans.py` |
| 13 | `feat: derive PCA from the sample covariance matrix` | `pymlkit/decomposition/`, `tests/test_pca.py` |
| 14 | `feat: load benchmark datasets and build reference pairs` | `benchmarks/__init__.py`, `benchmarks/datasets.py`, `benchmarks/comparisons.py` |
| 15 | `feat: measure isolated model runs and export results` | `benchmarks/run_all.py`, `benchmarks/results/` |
| 16 | `feat: expose bounded training and inference endpoints` | `api/__init__.py`, `api/main.py`, `api/schemas.py`, `api/datasets.py` |
| 17 | `feat: stream training snapshots and same-split races` | `api/training.py`, `api/tests/` |
| 18 | `chore: set up the Next.js laboratory shell` | `frontend/package*.json`, `frontend/*config*`, `frontend/next-env.d.ts`, `frontend/.env.example`, `frontend/app/layout.tsx`, `frontend/app/globals.css`, `frontend/components/navigation.tsx` |
| 19 | `feat: tell the project story with live benchmark data` | `frontend/app/page.tsx`, `frontend/components/architecture-diagram.tsx`, `frontend/components/benchmark-table.tsx`, `frontend/lib/api.ts`, `frontend/lib/types.ts` |
| 20 | `feat: draw streamed boundaries and loss curves` | `frontend/app/playground/`, `frontend/components/training-controls.tsx`, `frontend/components/plots.tsx`, `frontend/components/laboratory.tsx`, `frontend/lib/training-stream.ts` |
| 21 | `feat: compare both implementations in race mode` | `frontend/app/race/`, remaining race changes in `frontend/components/laboratory.tsx` |
| 22 | `docs: add seven executable model experiments` | `examples/`, `scripts/run_notebooks.py` |
| 23 | `docs: publish derivations and measured charts` | `mkdocs.yml`, `docs/`, `scripts/build_docs_assets.py`, `.github/workflows/docs.yml` |
| 24 | `chore: verify the release and wire Python and frontend CI` | `.github/workflows/ci.yml`, `README.md`, `LICENSE`, final metadata changes in `pyproject.toml` |

Some package exports and shared files span multiple steps. Stage the corresponding
hunks with `git add -p`; keep later exports out until their modules exist. Likewise,
review the race additions after the standalone playground. If splitting a shared
file would leave a commit broken, combine those pieces rather than force this list.

For each algorithm review, run its test file and work through the small example in
its notebook. The derivation pages explain the reasoning behind the implementation;
being able to reproduce those steps matters more than the number of commits.
