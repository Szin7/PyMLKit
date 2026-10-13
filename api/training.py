import asyncio
import json
import queue
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.comparisons import evaluate, make_model
from pymlkit.clustering.kmeans import _assign
from pymlkit.linear_model.logistic_regression import _sigmoid
from pymlkit.metrics import accuracy, rmse

POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pymlkit")
SLOTS = threading.BoundedSemaphore(2)
MODELS = OrderedDict()
MODEL_LOCK = threading.Lock()
MAX_MODELS = 12


class CancelledRun(Exception):
    pass


def remember(model, scaler, algorithm):
    model_id = uuid.uuid4().hex
    with MODEL_LOCK:
        MODELS[model_id] = (model, scaler, algorithm)
        while len(MODELS) > MAX_MODELS:
            MODELS.popitem(last=False)
    return model_id


def get_model(model_id):
    with MODEL_LOCK:
        return MODELS.get(model_id)


def _train(request, data, implementation, publish, cancelled):
    algorithm = request.algorithm
    started = time.perf_counter()
    publish({"type": "started", "implementation": implementation})
    model = make_model(algorithm, implementation, request.model_dump(), data["X_train"])
    X, y, test, truth = (data[k] for k in ("X_train", "y_train", "X_test", "y_test"))
    grid = data["grid"]
    interval = max(1, request.n_iters // 40)
    forest_test = np.zeros((len(test), len(np.unique(y))))
    forest_grid = np.zeros((len(grid), forest_test.shape[1]))

    def callback(event):
        if cancelled.is_set():
            raise CancelledRun()
        epoch = event.get("epoch", event.get("tree", 0))
        if (
            algorithm != "random_forest"
            and epoch % interval
            and epoch != request.n_iters
        ):
            return
        update = {
            "type": "progress",
            "implementation": implementation,
            "epoch": epoch,
            "elapsed_s": time.perf_counter() - started,
        }
        if algorithm in {"linear_regression", "logistic_regression"}:
            z = test @ event["w"] + event["b"]
            surface = grid @ event["w"] + event["b"]
            update["loss"] = event["loss"]
            if algorithm == "logistic_regression":
                pred = event["classes"][(_sigmoid(z) >= 0.5).astype(int)]
                update.update(
                    metric="accuracy",
                    value=accuracy(truth, pred),
                    surface=_sigmoid(surface).tolist(),
                    surface_kind="probability",
                )
            else:
                update.update(
                    metric="rmse",
                    value=rmse(truth, z),
                    surface=surface.tolist(),
                    surface_kind="continuous",
                )
        elif algorithm == "kmeans":
            update.update(
                loss=event["inertia"],
                metric="cluster_rmse",
                value=float(np.sqrt(_assign(test, event["centers"])[1] / len(test))),
                surface=_assign(grid, event["centers"])[0].tolist(),
                point_labels=_assign(data["points"], event["centers"])[0].tolist(),
                centers=event["centers"].tolist(),
                surface_kind="classes",
            )
        elif algorithm == "random_forest":
            tree, classes = event["estimator"], event["classes"]
            cols = np.searchsorted(classes, tree.classes_)
            forest_test[:, cols] += tree.predict_proba(test)
            forest_grid[:, cols] += tree.predict_proba(grid)
            update.update(
                metric="accuracy",
                value=accuracy(truth, classes[forest_test.argmax(1)]),
                surface=forest_grid.argmax(1).tolist(),
                surface_kind="classes",
            )
        publish(update)

    fit_start = time.perf_counter()
    if implementation == "pymlkit" and algorithm in {
        "linear_regression",
        "logistic_regression",
        "random_forest",
        "kmeans",
    }:
        model.fit(X, y, callback=callback)
    else:
        model.fit(X, y)
    fit_s = time.perf_counter() - fit_start
    if cancelled.is_set():
        raise CancelledRun()
    metric, value = evaluate(model, algorithm, test, truth)
    result = {
        "type": "result",
        "implementation": implementation,
        "metric": metric,
        "value": value,
        "fit_s": fit_s,
        "elapsed_s": time.perf_counter() - started,
        "epoch": getattr(model, "n_iters_", getattr(model, "n_iter_", 1)),
    }
    if algorithm == "random_forest":
        result["epoch"] = len(model.estimators_)
    if algorithm == "pca":
        projection = model.transform(data["points"])
        if projection.shape[1] == 1:
            projection = np.column_stack((projection[:, 0], np.zeros(len(projection))))
        result.update(
            projection=projection.tolist(),
            explained_variance=model.explained_variance_ratio_.tolist(),
        )
    else:
        if algorithm == "logistic_regression":
            result.update(
                surface=model.predict_proba(grid)[:, 1].tolist(),
                surface_kind="probability",
            )
        elif algorithm == "linear_regression":
            result.update(
                surface=model.predict(grid).tolist(), surface_kind="continuous"
            )
        else:
            pred = model.predict(grid)
            result.update(surface=pred.tolist(), surface_kind="classes")
        if algorithm == "kmeans":
            result.update(
                centers=model.cluster_centers_.tolist(),
                point_labels=model.predict(data["points"]).tolist(),
            )
    result["model_id"] = remember(model, data["scaler"], algorithm)
    publish(result)


async def training_stream(request, data):
    updates = queue.Queue(maxsize=128)
    cancelled = threading.Event()
    implementations = ["pymlkit", "sklearn"] if request.race else ["pymlkit"]

    def publish(event):
        while not cancelled.is_set():
            try:
                updates.put(event, timeout=0.1)
                return
            except queue.Full:
                continue
        raise CancelledRun()

    def worker(implementation):
        try:
            _train(request, data, implementation, publish, cancelled)
        except CancelledRun:
            pass
        except Exception as error:
            if not cancelled.is_set():
                publish(
                    {
                        "type": "error",
                        "implementation": implementation,
                        "message": f"{type(error).__name__}: {error}",
                    }
                )
        finally:
            if not cancelled.is_set():
                publish({"type": "finished", "implementation": implementation})

    futures = []
    try:
        yield "data: " + json.dumps({"type": "session", "race": request.race}) + "\n\n"
        futures = [POOL.submit(worker, item) for item in implementations]
        finished = 0
        while finished < len(implementations):
            try:
                event = await asyncio.to_thread(updates.get, True, 0.3)
            except queue.Empty:
                yield ": heartbeat\n\n"
                continue
            if event["type"] == "finished":
                finished += 1
            # NumPy scalar iteration counts may occur in reference estimators.
            yield (
                "data: "
                + json.dumps(event, default=lambda v: v.item(), allow_nan=False)
                + "\n\n"
            )
    finally:
        cancelled.set()

        # Keep the concurrency slot until running non-interruptible fits finish too.
        def release():
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass
            SLOTS.release()

        POOL.submit(release)
