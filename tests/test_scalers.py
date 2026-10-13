import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.preprocessing import MinMaxScaler, StandardScaler

SCALERS = [StandardScaler, MinMaxScaler]


@pytest.fixture
def scaling_data():
    return np.array([[1, 10], [3, 20], [5, 30]], dtype=float)


def test_standard_scaling_by_hand(scaling_data):
    scaler = StandardScaler()
    Z = scaler.fit_transform(scaling_data)
    assert_array_equal(scaler.mean_, [3, 20])
    assert_allclose(scaler.var_, [8 / 3, 200 / 3])
    assert_allclose(scaler.scale_, np.sqrt([8 / 3, 200 / 3]))
    z = np.sqrt(3 / 2)
    assert_allclose(Z, [[-z, -z], [0, 0], [z, z]])
    assert_allclose(Z.mean(axis=0), [0, 0], atol=1e-15)
    assert_allclose(Z.var(axis=0), [1, 1])


def test_minmax_scaling_by_hand(scaling_data):
    scaler = MinMaxScaler()
    Z = scaler.fit_transform(scaling_data)
    assert_array_equal(scaler.data_min_, [1, 10])
    assert_array_equal(scaler.data_max_, [5, 30])
    assert_array_equal(scaler.data_range_, [4, 20])
    assert_allclose(scaler.scale_, [1 / 4, 1 / 20])
    assert_allclose(Z, [[0, 0], [0.5, 0.5], [1, 1]])


def test_standard_uses_training_statistics_on_new_data():
    scaler = StandardScaler().fit([[0], [2]])
    assert_array_equal(scaler.transform([[3], [5]]), [[2], [4]])
    assert_array_equal(scaler.mean_, [1])
    assert_array_equal(scaler.scale_, [1])


def test_minmax_uses_training_range_and_does_not_clip():
    scaler = MinMaxScaler().fit([[0], [2]])
    assert_array_equal(scaler.transform([[-2], [4]]), [[-1], [2]])
    assert_array_equal(scaler.data_min_, [0])
    assert_array_equal(scaler.data_max_, [2])


@pytest.mark.parametrize("cls", SCALERS)
@pytest.mark.parametrize("value", [7.0, 0.1])
def test_constant_column_maps_to_zero(cls, value):
    X = np.array([[1, value], [2, value], [3, value]])
    scaler = cls().fit(X)
    assert_array_equal(scaler.transform(X)[:, 1], [0, 0, 0])
    assert scaler.scale_[1] == 1
    # A later change in that feature is still visible, not forced to zero.
    assert scaler.transform([[2, value + 1]])[0, 1] == pytest.approx(1)


@pytest.mark.parametrize("cls", SCALERS)
def test_single_training_sample(cls):
    scaler = cls().fit([[4, 9]])
    assert_array_equal(scaler.transform([[4, 9]]), [[0, 0]])
    assert_array_equal(scaler.transform([[5, 7]]), [[1, -2]])


@pytest.mark.parametrize("cls", SCALERS)
def test_fit_returns_self_and_accepts_unused_y(cls, scaling_data):
    scaler = cls()
    assert scaler.fit(scaling_data, [0, 1, 1]) is scaler
    assert scaler.n_features_in_ == 2


@pytest.mark.parametrize("cls", SCALERS)
def test_fit_transform_matches_separate_calls(cls, scaling_data):
    separate = cls().fit(scaling_data).transform(scaling_data)
    assert_allclose(cls().fit_transform(scaling_data), separate)


@pytest.mark.parametrize("cls", SCALERS)
def test_transform_before_fit(cls):
    with pytest.raises(RuntimeError, match="call fit first"):
        cls().transform([[1]])


@pytest.mark.parametrize("cls", SCALERS)
@pytest.mark.parametrize("method", ["fit", "fit_transform", "transform"])
@pytest.mark.parametrize(
    "X",
    [
        [1, 2],
        np.empty((0, 2)),
        np.empty((2, 0)),
        [[[1, 2]]],
        [[1, np.nan]],
        [[np.inf, 2]],
        [["1", "2"]],
        [[1j, 2j]],
    ],
)
def test_invalid_input(cls, method, X):
    scaler = cls().fit([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        getattr(scaler, method)(X)


@pytest.mark.parametrize("cls", SCALERS)
def test_transform_checks_feature_count(cls, scaling_data):
    scaler = cls().fit(scaling_data)
    with pytest.raises(ValueError, match="Expected 2 features, got 1"):
        scaler.transform([[1]])
    assert scaler.transform([[1, 10]]).shape == (1, 2)


@pytest.mark.parametrize("cls", SCALERS)
def test_refit_replaces_statistics_and_feature_count(cls, scaling_data):
    scaler = cls().fit(scaling_data)
    assert scaler.fit([[10], [20]]) is scaler
    assert scaler.n_features_in_ == 1
    expected = [[-1], [1]] if cls is StandardScaler else [[0], [1]]
    assert_allclose(scaler.transform([[10], [20]]), expected)
    with pytest.raises(ValueError, match="Expected 1 features, got 2"):
        scaler.transform(scaling_data)


@pytest.mark.parametrize("cls", SCALERS)
def test_integer_readonly_input_and_independent_output(cls):
    X = np.array([[1, 10], [3, 20], [5, 30]])
    original = X.copy()
    X.setflags(write=False)
    scaler = cls().fit(X)
    Z = scaler.transform(X)
    assert Z.dtype == np.float64
    assert not np.shares_memory(X, Z)
    Z[0, 0] = 100
    assert_array_equal(X, original)


@pytest.mark.parametrize("cls", SCALERS)
def test_fit_does_not_keep_a_view_of_training_data(cls, scaling_data):
    scaler = cls().fit(scaling_data)
    query = [[2, 15]]
    before = scaler.transform(query)
    scaling_data[:] = 999
    assert_array_equal(scaler.transform(query), before)


@pytest.mark.parametrize("cls", SCALERS)
def test_one_feature_lists_preserve_shape(cls):
    Z = cls().fit_transform([[1], [2], [3]])
    assert Z.shape == (3, 1)
    assert np.isfinite(Z).all()
