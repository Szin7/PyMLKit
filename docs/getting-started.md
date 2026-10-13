# Getting started

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`.
For the full project, install `.[dev,bench,api,docs,examples]`. The package itself still
requires only NumPy; optional extras supply the application and tooling.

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
print(model.score(scaler.transform(X_test), y_test))
```

`X` must be a nonempty 2D finite real matrix. `y` must be a 1D finite vector;
classification accepts discrete numeric, boolean, or string labels. Object arrays,
missing values, and multioutput targets are rejected. Learned attributes end in `_`.
Fresh fits replace prior state. Preprocessing must be fitted on training rows only.

Run notebooks from `examples/` with `python -m jupyterlab`. Their data is generated
with NumPy, so they run without dataset downloads or sklearn imports.
