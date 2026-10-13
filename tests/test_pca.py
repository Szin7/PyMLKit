import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.decomposition import PCA


def test_covariance_eigenpair_by_hand():
    X = np.array([[-1, -1], [0, 0], [1, 1]])
    model = PCA(n_components=1).fit(X)
    assert_allclose(model.mean_, [0, 0])
    assert_allclose(model.components_, [[1 / np.sqrt(2), 1 / np.sqrt(2)]])
    assert_allclose(model.explained_variance_, [2])
    assert_allclose(model.explained_variance_ratio_, [1])
    assert_allclose(model.transform(X).ravel(), [-np.sqrt(2), 0, np.sqrt(2)])
    assert_allclose(model.inverse_transform(model.transform(X)), X, atol=1e-14)


def test_orthogonality_and_reconstruction_improve_with_more_components():
    X = np.random.default_rng(2).normal(size=(30, 4)) * [4, 3, 2, 1]
    errors = []
    for k in range(1, 5):
        model = PCA(k).fit(X)
        assert_allclose(model.components_ @ model.components_.T, np.eye(k), atol=1e-12)
        assert np.all(np.diff(model.explained_variance_) <= 0)
        assert 0 <= model.explained_variance_ratio_.sum() <= 1 + 1e-14
        errors.append(-model.score(X))
    assert np.all(np.diff(errors) <= 1e-12)
    assert errors[-1] < 1e-25


def test_transform_uses_training_mean_and_supports_one_feature():
    model = PCA(1).fit([[1], [3]])
    assert_allclose(model.transform([[5]]), [[3]])
    assert_allclose(model.inverse_transform([[3]]), [[5]])
    assert_allclose(model.explained_variance_, [2])


@pytest.mark.parametrize("row", [[2, 3], [0.1, 0.3]])
def test_constant_data_has_zero_explained_variance(row):
    model = PCA().fit([row, row, row])
    assert_array_equal(model.explained_variance_ratio_, [0, 0])
    assert model.score([row]) == 0


def test_wide_data_rank_and_default_component_count():
    X = np.array([[1, 2, 3, 4], [3, 4, 5, 6]])
    model = PCA().fit(X)
    assert model.n_components_ == 2
    assert model.transform(X).shape == (2, 2)
    assert_allclose(model.inverse_transform(model.transform(X)), X, atol=1e-12)


def test_inputs_are_not_mutated_or_retained():
    X = np.array([[1., 2], [3, 4], [5, 6]])
    before = X.copy()
    model = PCA(1).fit(X)
    Z = model.transform(X)
    assert_array_equal(X, before)
    X[:] = 999
    assert_allclose(model.inverse_transform(Z), before, atol=1e-12)


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_components(k):
    with pytest.raises(ValueError):
        PCA(k)


@pytest.mark.parametrize("X", [[1, 2], [[1, 2]], [[np.nan], [1]], np.empty((0, 2))])
def test_invalid_fit_data(X):
    with pytest.raises(ValueError):
        PCA().fit(X)


def test_fitted_and_feature_checks():
    model = PCA(1)
    with pytest.raises(RuntimeError):
        model.transform([[1, 2]])
    with pytest.raises(ValueError):
        PCA(3).fit([[1, 2], [3, 4]])
    model.fit([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        model.transform([[1]])
    with pytest.raises(ValueError):
        model.inverse_transform([[1, 2]])


def test_refit_and_fit_transform():
    model = PCA(1)
    X = [[0, 0], [1, 1], [2, 2]]
    assert_allclose(model.fit_transform(X), model.transform(X))
    model.fit([[1], [3]])
    assert model.n_features_in_ == 1
