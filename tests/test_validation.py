from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from pymlkit._validation import check_is_fitted, check_X, check_X_y, check_y


def test_lists_become_float_features():
    X = check_X([[1, 2], [3, 4]])
    assert X.dtype == np.float64
    assert_array_equal(X, [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize(
    "X, message",
    [
        (1, "2D"),
        ([1, 2], "2D"),
        ([[[1]]], "2D"),
        (np.empty((0, 2)), "at least one"),
        (np.empty((2, 0)), "at least one"),
        ([[np.nan]], "finite"),
        ([[np.inf]], "finite"),
        ([[-np.inf]], "finite"),
        ([[1j]], "real numeric"),
        ([["1"]], "real numeric"),
        (np.array([[1]], dtype=object), "real numeric"),
    ],
)
def test_bad_features(X, message):
    with pytest.raises(ValueError, match=message):
        check_X(X)


def test_ragged_features_rejected():
    with pytest.raises(ValueError):
        check_X([[1, 2], [3]])


def test_prediction_feature_count():
    with pytest.raises(ValueError, match="Expected 2 features, got 1"):
        check_X([[1], [2]], n_features=2)
    assert check_X([[1, 2]], n_features=2).shape == (1, 2)


def test_regression_targets_become_float():
    y = check_y([1, 3, 5], n_samples=3, numeric=True)
    assert y.dtype == np.float64
    assert_array_equal(y, [1, 3, 5])


@pytest.mark.parametrize("labels", [["cat", "dog"], [2, 7], [False, True]])
def test_class_labels_are_preserved(labels):
    assert_array_equal(check_y(labels, n_samples=2), labels)


@pytest.mark.parametrize(
    "y, message",
    [
        (1, "1D"),
        ([[1], [2]], "1D"),
        ([], "at least one"),
        ([1], "same number"),
        ([1, np.nan], "finite"),
        ([1, np.inf], "finite"),
        ([1j, 2j], "real numeric or string"),
        ([None, None], "real numeric or string"),
    ],
)
def test_bad_targets(y, message):
    with pytest.raises(ValueError, match=message):
        check_y(y, n_samples=2)


def test_regression_rejects_string_targets():
    with pytest.raises(ValueError, match="Regression targets"):
        check_y(["1", "2"], n_samples=2, numeric=True)


def test_validation_leaves_readonly_inputs_unchanged(regression_data):
    X, y = regression_data
    expected_X, expected_y = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    checked_X, checked_y = check_X_y(X, y, numeric=True)
    assert_array_equal(checked_X, expected_X)
    assert_array_equal(checked_y, expected_y)
    assert_array_equal(X, expected_X)
    assert_array_equal(y, expected_y)


def test_joint_validation_preserves_sample_alignment(classification_data):
    X, y = classification_data
    checked_X, checked_y = check_X_y(X, y)
    assert_array_equal(checked_X, X)
    assert_array_equal(checked_y, y)
    with pytest.raises(ValueError, match="same number"):
        check_X_y(X, y[:-1])


def test_fitted_check_requires_all_requested_attributes():
    model = SimpleNamespace(w_=np.zeros(2))
    with pytest.raises(RuntimeError, match="call fit first"):
        check_is_fitted(model, "w_", "b_")
    model.b_ = None
    with pytest.raises(RuntimeError, match="call fit first"):
        check_is_fitted(model, "w_", "b_")
    model.b_ = 0.0
    check_is_fitted(model, "w_", "b_")


def test_fitted_check_needs_an_explicit_attribute():
    with pytest.raises(ValueError, match="at least one learned attribute"):
        check_is_fitted(SimpleNamespace())
