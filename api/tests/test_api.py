import json

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def events(response):
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def test_dataset_and_benchmark_contract():
    assert client.get("/health").json() == {"status": "ok"}
    data = client.get("/datasets/moons?n_samples=40").json()
    assert len(data["points"]) == 40
    assert data["n_train"] == 30 and data["n_test"] == 10
    assert client.get("/datasets/moons?n_samples=20000").status_code == 422
    assert "results" in client.get("/benchmarks").json()


def test_stream_has_real_intermediate_epochs_and_inference():
    response = client.post("/train", json={"n_samples": 40, "n_iters": 6})
    assert response.status_code == 200
    stream = events(response)
    progress = [e for e in stream if e["type"] == "progress"]
    assert [e["epoch"] for e in progress] == list(range(7))
    assert progress[-1]["loss"] < progress[0]["loss"]
    result = next(e for e in stream if e["type"] == "result")
    pred = client.post(
        "/models/" + result["model_id"] + "/predict", json={"X": [[0, 0]]}
    )
    assert pred.status_code == 200
    assert len(pred.json()["predictions"]) == 1
    assert (
        client.post(
            "/models/" + result["model_id"] + "/predict", json={"X": [[0, 0, 0]]}
        ).status_code
        == 422
    )


def test_race_reports_both_implementations():
    stream = events(
        client.post(
            "/train",
            json={
                "race": True,
                "algorithm": "decision_tree",
                "n_samples": 40,
                "max_depth": 2,
            },
        )
    )
    assert {e["implementation"] for e in stream if e["type"] == "result"} == {
        "pymlkit",
        "sklearn",
    }
    assert not any(e["type"] == "progress" for e in stream)


def test_invalid_tasks_and_limits():
    assert (
        client.post(
            "/train", json={"algorithm": "logistic_regression", "dataset": "iris"}
        ).status_code
        == 422
    )
    assert client.post("/train", json={"n_iters": 99999}).status_code == 422
    assert client.post("/train", json={"algorithm": "naive_bayes"}).status_code == 422
    assert (
        client.post("/models/missing/predict", json={"X": [[0, 0]]}).status_code == 404
    )


# Exercise the serialization path, not only the estimator in isolation.
# Reference models sometimes return NumPy iteration counts instead of ints.
@pytest.mark.parametrize(
    "algorithm,dataset,extra",
    [
        ("linear_regression", "linear", {}),
        ("logistic_regression", "moons", {}),
        ("knn", "iris", {}),
        ("decision_tree", "iris", {}),
        ("random_forest", "iris", {"n_estimators": 3}),
        ("kmeans", "blobs", {}),
        ("pca", "blobs", {"n_components": 1}),
    ],
)
def test_every_algorithm_can_race_and_serve_inference(algorithm, dataset, extra):
    response = client.post(
        "/train",
        json={
            "algorithm": algorithm,
            "dataset": dataset,
            "race": True,
            "n_samples": 40,
            "n_iters": 8,
            **extra,
        },
    )
    assert response.status_code == 200
    stream = events(response)
    assert not [e for e in stream if e["type"] == "error"]
    results = [e for e in stream if e["type"] == "result"]
    assert len(results) == 2
    for result in results:
        assert result["fit_s"] >= 0
        pred = client.post(
            f"/models/{result['model_id']}/predict", json={"X": [[0, 0], [1, 1]]}
        )
        assert pred.status_code == 200
        key = "projection" if algorithm == "pca" else "predictions"
        assert len(pred.json()[key]) == 2
    updates = [e for e in stream if e["type"] == "progress"]
    if algorithm == "random_forest":
        assert all(result["epoch"] == 3 for result in results)
        assert [e["epoch"] for e in updates] == [1, 2, 3]
    if algorithm == "kmeans":
        assert len(updates) >= 2
        assert updates[-1]["loss"] <= updates[0]["loss"]
