"""External datasets live here, never inside the algorithm package."""

import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_iris,
    load_wine,
    make_blobs,
)

DATA = Path(__file__).parent / "data"
NAMES = ("breast_cancer", "iris", "california_housing", "wine", "blobs", "mnist")


def _housing():
    archive = DATA / "houses.zip"
    if not archive.exists():
        try:
            data = fetch_california_housing(data_home=DATA, n_retries=1, delay=0.1)
            return data.data, data.target
        except (urllib.error.URLError, OSError):
            # The original StatLib archive is still public when Figshare is unavailable.
            with urllib.request.urlopen(
                "https://lib.stat.cmu.edu/datasets/houses.zip", timeout=40
            ) as response:
                archive.write_bytes(response.read())
    expected = "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("StatLib housing archive checksum does not match.")
    with zipfile.ZipFile(archive) as zipped:
        text = zipped.read("cadata.txt").decode("cp1252")
    raw = np.loadtxt(io.StringIO(text), skiprows=27)
    if raw.shape != (20640, 9):
        raise ValueError("Unexpected California Housing shape.")
    # Original order: value, income, age, rooms, bedrooms, population,
    # households, latitude, longitude. Match sklearn's per-household features.
    X, y = raw[:, 1:].copy(), raw[:, 0] / 100000.0
    X[:, 2] /= X[:, 5]
    X[:, 3] /= X[:, 5]
    X[:, 5] = X[:, 4] / X[:, 5]
    return X, y


def load_dataset(name, max_samples=1200, seed=42):
    DATA.mkdir(exist_ok=True)
    if name in {"breast_cancer", "iris", "wine"}:
        loader = {
            "breast_cancer": load_breast_cancer,
            "iris": load_iris,
            "wine": load_wine,
        }[name]
        data = loader()
        X, y = data.data, data.target
    elif name == "california_housing":
        X, y = _housing()
    elif name == "blobs":
        X, y = make_blobs(
            n_samples=max_samples,
            centers=3,
            cluster_std=0.8,
            n_features=2,
            random_state=seed,
        )
    elif name == "mnist":
        path = DATA / "mnist.npz"
        if not path.exists():
            url = (
                "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
            )
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            path.write_bytes(payload)
        with np.load(path) as data:
            X = data["x_train"].reshape(-1, 784)
            y = data["y_train"]
    else:
        raise ValueError(f"Unknown dataset: {name}")
    if len(X) > max_samples:
        rows = np.random.default_rng(seed).choice(len(X), max_samples, replace=False)
        X, y = X[rows], y[rows]
    X = np.asarray(X, dtype=float)
    if name == "mnist":
        X /= 255.0
    return X, np.asarray(y)
