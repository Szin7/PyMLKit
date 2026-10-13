"""Reference estimators and measurement code. sklearn stays in this directory."""

import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from sklearn.cluster import KMeans as SKKMeans
from sklearn.decomposition import PCA as SKPCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression as SKLinear
from sklearn.linear_model import LogisticRegression as SKLogistic
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from pymlkit.clustering import KMeans
from pymlkit.decomposition import PCA
from pymlkit.linear_model import LinearRegression, LogisticRegression
from pymlkit.metrics import accuracy, rmse
from pymlkit.neighbors import KNN
from pymlkit.optimization import GradientDescent, Momentum
from pymlkit.tree import DecisionTree, RandomForest

ALGORITHMS = (
    "linear_regression",
    "logistic_regression",
    "knn",
    "decision_tree",
    "random_forest",
    "kmeans",
    "pca",
)


def make_model(algorithm, implementation, config, X_train=None):
    own = implementation == "pymlkit"
    seed = config.get("seed", 42)
    n_iters = config.get("n_iters", 1500)
    lr = config.get("lr", 0.03)
    depth = config.get("max_depth", 8)
    trees = config.get("n_estimators", 15)
    k = config.get("n_neighbors", 5)
    optimizer = (
        Momentum if config.get("optimizer") == "momentum" else GradientDescent
    )(lr=lr)
    if algorithm == "linear_regression":
        return LinearRegression(n_iters, optimizer) if own else SKLinear()
    if algorithm == "logistic_regression":
        return (
            LogisticRegression(n_iters, optimizer)
            if own
            else SKLogistic(C=np.inf, max_iter=n_iters, tol=1e-7)
        )
    if algorithm == "knn":
        return KNN(k) if own else KNeighborsClassifier(n_neighbors=k, algorithm="brute")
    if algorithm == "decision_tree":
        kwargs = dict(max_depth=depth, min_samples_leaf=2, random_state=seed)
        return DecisionTree(**kwargs) if own else DecisionTreeClassifier(**kwargs)
    if algorithm == "random_forest":
        kwargs = dict(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=seed,
        )
        return (
            RandomForest(**kwargs)
            if own
            else RandomForestClassifier(**kwargs, n_jobs=1)
        )
    if algorithm == "kmeans":
        clusters = config.get("n_clusters", 3)
        if own:
            return KMeans(clusters, max_iter=n_iters, tol=0, random_state=seed)
        rows = np.random.default_rng(seed).choice(len(X_train), clusters, replace=False)
        return SKKMeans(
            n_clusters=clusters,
            init=X_train[rows].copy(),
            n_init=1,
            max_iter=n_iters,
            tol=0,
            random_state=seed,
            algorithm="lloyd",
        )
    if algorithm == "pca":
        components = config.get("n_components", min(10, X_train.shape[1]))
        return PCA(components) if own else SKPCA(components, svd_solver="full")
    raise ValueError(f"Unknown algorithm: {algorithm}")


def evaluate(model, algorithm, X, y):
    if algorithm == "pca":
        reconstruction = model.inverse_transform(model.transform(X))
        return "reconstruction_rmse", float(np.sqrt(np.mean((X - reconstruction) ** 2)))
    if algorithm == "kmeans":
        return "cluster_rmse", float(np.sqrt(-model.score(X) / len(X)))
    pred = model.predict(X)
    if algorithm == "linear_regression":
        return "rmse", rmse(y, pred)
    return "accuracy", accuracy(y, pred)


def measure(model, algorithm, X_train, y_train, X_test, y_test):
    # /proc/self also works when a container virtualizes process IDs.
    def rss():
        statm = Path("/proc/self/statm")
        if statm.exists():
            return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return psutil.Process().memory_info().rss

    base = rss()
    samples = [base]
    done = threading.Event()

    def sample():
        while not done.wait(0.002):
            samples.append(rss())

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_s = time.perf_counter() - start
        start = time.perf_counter()
        if algorithm == "pca":
            model.transform(X_test)
        else:
            model.predict(X_test)
        predict_s = time.perf_counter() - start
        metric, value = evaluate(model, algorithm, X_test, y_test)
        samples.append(rss())
    finally:
        done.set()
        thread.join()
    return {
        "metric": metric,
        "value": value,
        "train_s": train_s,
        "predict_s": predict_s,
        "peak_rss_mb": max(samples) / 2**20,
        "rss_increase_mb": (max(samples) - base) / 2**20,
    }
