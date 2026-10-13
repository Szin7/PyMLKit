import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.clustering import KMeans


def test_one_cluster_by_hand():
    model = KMeans(n_clusters=1, random_state=0).fit([[0, 0], [2, 0], [4, 0]])
    assert_allclose(model.cluster_centers_, [[2, 0]])
    assert model.inertia_ == 8
    assert model.score([[0, 0], [2, 0], [4, 0]]) == -8
    assert_array_equal(model.labels_, [0, 0, 0])


def test_separated_clusters_and_decreasing_objective():
    X = np.array([[0, 0], [0, 2], [10, 0], [10, 2]])
    model = KMeans(n_clusters=2, random_state=1, tol=0).fit(X)
    centers = model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])]
    assert_allclose(centers, [[0, 1], [10, 1]])
    assert model.inertia_ == 4
    assert np.all(np.diff(model.inertia_history_) <= 1e-12)
    assert model.converged_
    assert_array_equal(model.labels_, model.predict(X))
    assert model.predict([[0, 1]])[0] != model.predict([[10, 1]])[0]


def test_empty_clusters_keep_finite_centers():
    model = KMeans(n_clusters=3, random_state=2).fit([[1], [1], [1]])
    assert_allclose(model.cluster_centers_, [[1], [1], [1]])
    assert model.inertia_ == 0
    assert model.converged_


def test_iteration_limit_and_history_consistency():
    X = np.array([[0], [1], [2], [5], [9], [12]])
    model = KMeans(n_clusters=2, max_iter=1, random_state=3).fit(X)
    assert model.n_iters_ == 1
    assert len(model.inertia_history_) == 2
    assert model.inertia_history_[-1] == model.inertia_
    assert_array_equal(model.predict(X), model.labels_)


def test_callback_snapshots_and_refit():
    X = [[0], [1], [10], [11]]
    events = []
    model = KMeans(n_clusters=2, random_state=0).fit(X, callback=events.append)
    first = model.cluster_centers_.copy()
    assert [e["epoch"] for e in events] == list(range(model.n_iters_ + 1))
    assert_allclose([e["inertia"] for e in events], model.inertia_history_)
    events[-1]["centers"][:] = 999
    assert_allclose(model.fit(X).cluster_centers_, first)


def test_input_independence_and_fitted_checks():
    X = np.array([[1.0], [2.0]])
    model = KMeans(n_clusters=1)
    with pytest.raises(RuntimeError):
        model.predict(X)
    model.fit(X)
    X[:] = 999
    assert_allclose(model.cluster_centers_, [[1.5]])
    with pytest.raises(ValueError):
        model.predict([[1, 2]])


@pytest.mark.parametrize("kwargs", [{"n_clusters": 0}, {"n_clusters": True},
    {"max_iter": 0}, {"tol": -1}, {"tol": np.inf}, {"random_state": -1}])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        KMeans(**kwargs)


@pytest.mark.parametrize("X", [[1, 2], [[np.nan]], np.empty((0, 1))])
def test_bad_shapes(X):
    with pytest.raises(ValueError):
        KMeans(n_clusters=1).fit(X)


def test_too_many_clusters():
    with pytest.raises(ValueError):
        KMeans(n_clusters=3).fit([[0], [1]])
