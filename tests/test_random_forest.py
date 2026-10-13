import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.tree import RandomForest


def test_probabilities_equal_hand_aligned_tree_average():
    X, y = [[0], [1], [2]], ["a", "b", "c"]
    model = RandomForest(n_estimators=12, random_state=2).fit(X, y)
    expected = np.zeros((3, 3))
    missing = False
    for tree in model.estimators_:
        missing |= len(tree.classes_) < 3
        for j, label in enumerate(tree.classes_):
            column = list(model.classes_).index(label)
            expected[:, column] += tree.predict_proba(X)[:, j] / 12
    assert missing
    assert_allclose(model.predict_proba(X), expected)
    assert_allclose(expected.sum(axis=1), 1)


def test_bootstrap_has_replacement_and_correct_size(classification_data):
    X, y = classification_data
    model = RandomForest(n_estimators=8, random_state=3).fit(X, y)
    assert len(model.estimators_) == 8
    assert all(len(rows) == len(X) for rows in model.estimators_samples_)
    assert any(len(np.unique(rows)) < len(X) for rows in model.estimators_samples_)
    assert all(np.all((rows >= 0) & (rows < len(X)))
               for rows in model.estimators_samples_)


def test_reproducible_fresh_fit_and_independent_trees(classification_data):
    X, y = classification_data
    model = RandomForest(n_estimators=8, random_state=4).fit(X, y)
    pred, rows = model.predict_proba(X), model.estimators_samples_
    old_trees = model.estimators_
    assert model.fit(X, y) is model
    assert_allclose(model.predict_proba(X), pred)
    for a, b in zip(rows, model.estimators_samples_):
        assert_array_equal(a, b)
    assert all(a is not b for a, b in zip(old_trees, model.estimators_))


def test_generalization_and_score_bounds():
    X = np.arange(30).reshape(-1, 1)
    y = np.repeat([0, 1, 2], 10)
    model = RandomForest(n_estimators=15, max_depth=4, random_state=0).fit(X, y)
    assert_array_equal(model.predict([[2.5], [14.5], [26.5]]), [0, 1, 2])
    assert 0.9 < model.score(X, y) <= 1


def test_callback_is_per_tree_and_isolated(classification_data):
    X, y = classification_data
    events = []
    model = RandomForest(n_estimators=3, random_state=2).fit(
        X, y, callback=events.append
    )
    assert [e["tree"] for e in events] == [1, 2, 3]
    before = model.predict_proba(X)
    events[0]["estimator"].root_.counts[:] = 0
    assert_allclose(model.predict_proba(X), before)


def test_one_class_and_tied_probabilities():
    model = RandomForest(n_estimators=3, random_state=0).fit([[1]], ["only"])
    assert_array_equal(model.predict_proba([[8]]), [[1]])
    assert_array_equal(model.predict([[8]]), ["only"])


@pytest.mark.parametrize("kwargs", [{"n_estimators": 0}, {"n_estimators": True},
    {"max_depth": -1}, {"max_features": 0}, {"random_state": -1}])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        RandomForest(**kwargs)


@pytest.mark.parametrize("X,y", [([1, 2], [0, 1]), ([[1], [2]], [[0], [1]]),
    ([[1], [2]], [0]), ([[1], [2]], [0.1, 0.2]), ([[np.nan], [2]], [0, 1])])
def test_bad_fit_data(X, y):
    with pytest.raises(ValueError):
        RandomForest(n_estimators=2).fit(X, y)


def test_predict_validation():
    model = RandomForest(n_estimators=2)
    with pytest.raises(RuntimeError):
        model.predict([[1]])
    model.fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.predict([[1, 2]])
    with pytest.raises(ValueError):
        model.score([[0], [1]], [0])


def test_no_global_rng_or_input_mutation(classification_data):
    X, y = classification_data
    old_X, old_y = X.copy(), y.copy()
    before = np.random.get_state()
    X.setflags(write=False)
    y.setflags(write=False)
    RandomForest(n_estimators=3, random_state=1).fit(X, y)
    after = np.random.get_state()
    assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert_array_equal(X, old_X)
    assert_array_equal(y, old_y)
