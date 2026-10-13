# V1 verification

Local verification on 27 September 2026, using Python 3.12.14, NumPy 2.3.5,
scikit-learn 1.8.0, Node 24.19.0, and the committed frontend lockfile.
These results describe the local checks, not an external GitHub Actions run.

| Check | Observed result |
|---|---|
| `python -m pytest tests api/tests -q` | 586 passed: 575 core tests and 11 API tests |
| `python -m ruff check .` | Passed, including notebook source cells |
| `npm run lint` | Passed |
| `npm run build` | Passed, including TypeScript checks and all three routes |
| `python -m mkdocs build --strict` | Passed |
| `python -m pip wheel . --no-deps --no-build-isolation` | Built `pymlkit-0.1.0-py3-none-any.whl` |
| Quick benchmark run | 40 successful rows, all six requested dataset families |
| Seven example notebooks | All cells executed; numerical output and rendered PNG figures saved |
| Browser: overview | Live table loaded; Mermaid diagram rendered |
| Browser: playground | All seven algorithm selections trained to completion |
| Browser: race | PyMLKit and sklearn completed on the shared split |
| Browser: mobile | 390-pixel viewport, no horizontal page overflow |
| Browser: documentation | PCA page rendered four KaTeX equations |
| Browser console | No page errors in the checked flows |

The notebook kernel transport was unavailable in this environment. I used the
runner's `--in-process` mode, which executes the cells through IPython in a reset
namespace and captures text and figure outputs. The ordinary kernel-based runner
remains the default for local Jupyter installations.

The API integration tests exercise intermediate gradient epochs, cumulative forest
tree counts, KMeans loss, all seven reference races, and inference from returned
model IDs. They also check invalid task combinations and malformed input shapes.
The short eight-iteration logistic reference test emits a convergence warning;
it checks API serialization and serving, not optimizer convergence. Separate core
tests check learning convergence. The installed reference/TestClient versions also
emit parameter and deprecation warnings, without test failures.

Benchmark coverage uses compatible tasks, including the binary 0-vs-1 slice of
MNIST for logistic regression. Quick mode caps datasets at 1,200 rows and uses one
measurement per row. Downloaded raw data and dependency caches are excluded from
the source bundle; the recorded measurements and their charts are included.

## Publishing status

The GitHub Actions files are ready to run after this source is pushed to a
repository. Set the repository's Pages source to GitHub Actions and replace the
README badge's repository placeholder. The documentation workflow publishes on
`main`; the FastAPI/Next.js application is provided with local startup instructions.
No public application or Pages URL has been created for this bundle.
