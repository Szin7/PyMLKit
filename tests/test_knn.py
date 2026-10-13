import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.base import Estimator
from pymlkit.neighbors import KNN


def test_multiclass_votes_by_hand():
    X = [[0], [1], [2], [10], [11], [12]]
    y = ["a", "b", "b", "c", "c", "a"]
    model = KNN(n_neighbors=3)
    assert model.fit(X, y) is model
    assert isinstance(model, Estimator)
    assert_array_equal(model.classes_, ["a", "b", "c"])
    assert_array_equal(model.predict([[1], [11]]), ["b", "c"])
    assert_allclose(model.predict_proba([[1], [11]]), [[1/3, 2/3, 0], [1/3, 0, 2/3]])


def test_euclidean_distance_uses_every_feature():
    # From the origin: distances are 3 and sqrt(8). Manhattan would disagree.
    model = KNN(n_neighbors=1).fit([[3, 0], [2, 2]], ["axis", "diagonal"])
    assert_array_equal(model.predict([[0, 0]]), ["diagonal"])


def test_vote_tie_chooses_first_sorted_class():
    model = KNN(n_neighbors=2).fit([[0], [2]], ["z", "a"])
    assert_array_equal(model.predict_proba([[0.5]]), [[0.5, 0.5]])
    assert_array_equal(model.predict([[0.5]]), ["a"])


def test_distance_tie_at_cutoff_follows_training_order():
    first = KNN(n_neighbors=1).fit([[-1], [1]], ["z", "a"])
    reversed_rows = KNN(n_neighbors=1).fit([[1], [-1]], ["a", "z"])
    assert_array_equal(first.predict([[0]]), ["z"])
    assert_array_equal(reversed_rows.predict([[0]]), ["a"])


def test_duplicate_points_are_separate_votes():
    model = KNN(n_neighbors=3).fit([[1], [1], [1], [2]], [0, 1, 1, 0])
    assert_allclose(model.predict_proba([[1]]), [[1/3, 2/3]])
    assert_array_equal(model.predict([[1]]), [1])


def test_one_neighbor_recovers_distinct_training_rows(classification_data):
    X, y = classification_data
    model = KNN(n_neighbors=1).fit(X, y)
    assert model.score(X, y) == 1.0
    assert_array_equal(model.predict([[-3, -1], [1, 3]]), [0, 1])


def test_all_training_rows_can_be_neighbors():
    model = KNN(n_neighbors=4).fit([[0], [1], [2], [3]], [0, 1, 1, 1])
    assert_allclose(model.predict_proba([[-100], [100]]), [[0.25, 0.75]] * 2)


def test_single_sample_and_single_class():
    model = KNN(n_neighbors=1).fit([[2, 3]], ["only"])
    assert model.predict_proba([[4, 5]]).shape == (1, 1)
    assert_array_equal(model.predict_proba([[4, 5]]), [[1]])
    assert_array_equal(model.predict([[4, 5]]), ["only"])


@pytest.mark.parametrize("labels", [[-5, 10], [False, True], [2.0, 9.0]])
def test_label_values_and_dtype_are_preserved(labels):
    model = KNN(n_neighbors=1).fit([[0], [2]], labels)
    result = model.predict([[0], [2]])
    assert_array_equal(result, labels)
    assert result.dtype == np.asarray(labels).dtype


def test_probabilities_and_accuracy_are_bounded(classification_data):
    X, y = classification_data
    model = KNN(n_neighbors=3).fit(X, y)
    proba = model.predict_proba(X)
    assert np.all((proba >= 0) & (proba <= 1))
    assert_allclose(proba.sum(axis=1), 1)
    assert 0 <= model.score(X, y) <= 1
    assert model.score(X, 1 - model.predict(X)) == 0


@pytest.mark.parametrize("method", ["predict", "predict_proba", "score"])
def test_requires_fit(method):
    args = ([[1]], [0]) if method == "score" else ([[1]],)
    with pytest.raises(RuntimeError, match="call fit first"):
        getattr(KNN(), method)(*args)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, np.bool_(True), None, "3"])
def test_invalid_neighbor_count(k):
    with pytest.raises(ValueError, match="n_neighbors"):
        KNN(n_neighbors=k)


def test_numpy_integer_neighbor_count():
    model = KNN(n_neighbors=np.int64(1)).fit([[0], [1]], [0, 1])
    assert_array_equal(model.predict([[0]]), [0])


def test_more_neighbors_than_training_samples():
    with pytest.raises(ValueError, match="cannot exceed"):
        KNN(n_neighbors=3).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize(
    "X, y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [[0], [1]]),
        ([[1], [2]], [0]),
        (np.empty((0, 1)), []),
        ([[np.nan], [2]], [0, 1]),
        ([[1], [2]], [0, np.inf]),
        ([[1], [2]], [0.2, 0.8]),
    ],
)
def test_invalid_training_inputs(X, y):
    with pytest.raises(ValueError):
        KNN(n_neighbors=1).fit(X, y)


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
@pytest.mark.parametrize("X", [[[1, 2]], [1, 2], [[np.inf]], np.empty((0, 1))])
def test_invalid_prediction_inputs(method, X):
    model = KNN(n_neighbors=1).fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        getattr(model, method)(X)


def test_score_rejects_misaligned_targets():
    model = KNN(n_neighbors=1).fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.score([[0], [1]], [0])


def test_training_data_is_copied(classification_data):
    X, y = classification_data
    model = KNN(n_neighbors=1).fit(X, y)
    query = X.copy()
    expected = model.predict(query)
    X[:] = 100
    y[:] = 99
    assert_array_equal(model.predict(query), expected)
    assert not np.shares_memory(model.X_train_, X)
    assert not np.shares_memory(model.y_train_, y)


def test_readonly_training_and_query_arrays(classification_data):
    X, y = classification_data
    expected_X, expected_y = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    model = KNN(n_neighbors=1).fit(X, y)
    model.predict(X)
    assert_array_equal(X, expected_X)
    assert_array_equal(y, expected_y)


def test_refit_replaces_data_classes_and_feature_count():
    model = KNN(n_neighbors=1).fit([[0], [1]], [0, 1])
    model.fit([[2, 3], [4, 5]], ["a", "b"])
    assert model.n_features_in_ == 2
    assert_array_equal(model.classes_, ["a", "b"])
    assert_array_equal(model.predict([[2, 3]]), ["a"])
    with pytest.raises(ValueError):
        model.predict([[0]])


def test_failed_refit_preserves_previous_model():
    model = KNN(n_neighbors=2).fit([[0], [1]], [0, 1])
    before = model.predict_proba([[0]])
    with pytest.raises(ValueError):
        model.fit([[0]], [0])
    assert_array_equal(model.predict_proba([[0]]), before)


def test_large_shared_offset_does_not_lose_small_distances():
    # Direct subtraction avoids cancellation in ||x||² + ||y||² - 2*x@y.
    model = KNN(n_neighbors=1).fit([[1e12 + 3], [1e12 + 1]], [0, 1])
    assert_array_equal(model.predict([[1e12]]), [1])


def test_distance_overflow_raises_instead_of_selecting_arbitrary_neighbors():
    model = KNN(n_neighbors=1).fit([[1e308]], [0])
    with pytest.raises(FloatingPointError):
        model.predict([[-1e308]])
