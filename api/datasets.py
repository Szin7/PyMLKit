import numpy as np

from benchmarks.datasets import load_dataset
from pymlkit.preprocessing import StandardScaler, train_test_split

CATALOG = [
    {
        "id": "moons",
        "name": "Two moons",
        "task": "binary",
        "detail": "Nonlinear · synthetic",
    },
    {
        "id": "blobs",
        "name": "Three islands",
        "task": "multiclass",
        "detail": "Three Gaussian clusters",
    },
    {
        "id": "linear",
        "name": "Noisy plane",
        "task": "regression",
        "detail": "Two features · continuous target",
    },
    {
        "id": "iris",
        "name": "Iris",
        "task": "multiclass",
        "detail": "Sepal length & width only",
    },
    {
        "id": "breast_cancer",
        "name": "Breast Cancer",
        "task": "binary",
        "detail": "Mean radius & texture only",
    },
]


def prepare_dataset(name, n_samples=240, seed=42):
    rng = np.random.default_rng(seed)
    if name == "moons":
        a = np.linspace(0, np.pi, n_samples // 2)
        b = np.linspace(0, np.pi, n_samples - len(a))
        X = np.vstack(
            (
                np.column_stack((np.cos(a), np.sin(a))),
                np.column_stack((1 - np.cos(b), 0.5 - np.sin(b))),
            )
        )
        X += rng.normal(0, 0.12, size=X.shape)
        y = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    elif name == "blobs":
        y = np.arange(n_samples) % 3
        centers = np.array([[-2, -1], [0, 2], [2, -1]])
        X = centers[y] + rng.normal(0, 0.55, size=(n_samples, 2))
    elif name == "linear":
        X = rng.uniform(-2, 2, size=(n_samples, 2))
        y = 2 * X[:, 0] - 1.5 * X[:, 1] + 0.7 + rng.normal(0, 0.3, n_samples)
    elif name in {"iris", "breast_cancer"}:
        X, y = load_dataset(name, max_samples=n_samples, seed=seed)
        X = X[:, :2]
    else:
        raise ValueError("Unknown dataset")
    train_ids, test_ids, _, _ = train_test_split(
        np.arange(len(X)).reshape(-1, 1), y, test_size=0.25, random_state=seed
    )
    train_ids, test_ids = train_ids.ravel().astype(int), test_ids.ravel().astype(int)
    scaler = StandardScaler().fit(X[train_ids])
    scaled = scaler.transform(X)
    low, high = scaled.min(axis=0) - 0.35, scaled.max(axis=0) + 0.35
    size = 38
    gx, gy = np.meshgrid(
        np.linspace(low[0], high[0], size), np.linspace(low[1], high[1], size)
    )
    return {
        "X_train": scaled[train_ids],
        "X_test": scaled[test_ids],
        "y_train": y[train_ids],
        "y_test": y[test_ids],
        "scaler": scaler,
        "points": scaled,
        "labels": y,
        "test_ids": test_ids,
        "grid": np.column_stack((gx.ravel(), gy.ravel())),
        "grid_size": size,
        "bounds": [float(low[0]), float(high[0]), float(low[1]), float(high[1])],
    }


def public_dataset(data):
    return {
        "points": data["points"].tolist(),
        "labels": data["labels"].tolist(),
        "test_ids": data["test_ids"].tolist(),
        "bounds": data["bounds"],
        "grid_size": data["grid_size"],
        "n_train": len(data["X_train"]),
        "n_test": len(data["X_test"]),
    }
