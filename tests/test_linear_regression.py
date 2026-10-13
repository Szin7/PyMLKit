import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.base import Estimator
from pymlkit.linear_model import LinearRegression
from pymlkit.linear_model.linear_regression import _loss_and_grad
from pymlkit.metrics import mse
from pymlkit.optimization import GradientDescent, Momentum


def test_first_update_by_hand():
    model = LinearRegression(n_iters=1, optimizer=GradientDescent(lr=0.1))
    assert model.fit([[1], [2]], [3, 5]) is model
    assert isinstance(model, Estimator)
    assert_allclose(model.w_, [0.65])
    assert model.b_ == pytest.approx(0.4)
    assert_allclose(model.predict([[1], [2]]), [1.05, 1.70])
    assert_allclose(model.loss_history_, [8.5, 3.673125])
    assert model.n_iters_ == 1


def test_gradients_match_finite_differences():
    X = np.array([[1, -2], [0, 3], [2, 1]], dtype=float)
    y, w, b = np.array([3, -1, 2]), np.array([0.4, -0.7]), 0.2
    _, grads = _loss_and_grad(X, y, w, b)

    def loss(w, b):
        return np.mean((X @ w + b - y) ** 2) / 2

    eps = 1e-6
    numerical = np.zeros_like(w)
    for j in range(len(w)):
        plus, minus = w.copy(), w.copy()
        plus[j] += eps
        minus[j] -= eps
        numerical[j] = (loss(plus, b) - loss(minus, b)) / (2 * eps)
    numerical_b = (loss(w, b + eps) - loss(w, b - eps)) / (2 * eps)
    assert_allclose(grads["w"], numerical, rtol=1e-7, atol=1e-8)
    assert_allclose(grads["b"], numerical_b, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("cls", [GradientDescent, Momentum])
def test_learns_line_and_predicts_unseen_rows(cls, regression_data):
    X, y = regression_data
    model = LinearRegression(n_iters=2000, optimizer=cls(lr=0.05)).fit(X, y)
    assert_allclose(model.w_, [2], atol=1e-6)
    assert model.b_ == pytest.approx(1, abs=1e-6)
    assert_allclose(model.predict([[4], [5]]), [9, 11], atol=1e-6)
    assert 0.999999 < model.score(X, y) <= 1
    assert model.loss_history_[-1] < model.loss_history_[0] * 1e-10
    if cls is GradientDescent:
        assert np.all(np.diff(model.loss_history_) <= 1e-14)


def test_multiple_features_and_prediction_shape():
    X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    y = X @ np.array([2, -3]) + 4
    model = LinearRegression(n_iters=250, optimizer=GradientDescent(lr=0.1)).fit(X, y)
    assert model.w_.shape == (2,)
    assert isinstance(model.b_, float)
    assert model.n_features_in_ == 2
    assert_allclose(model.w_, [2, -3], atol=1e-8)
    assert model.b_ == pytest.approx(4, abs=1e-8)
    assert model.predict([[0, 0]]).shape == (1,)
    assert model.predict([[0, 0]])[0] == pytest.approx(4, abs=1e-8)


def test_default_optimizer_and_final_loss(regression_data):
    X, y = regression_data
    model = LinearRegression().fit(X, y)
    assert isinstance(model.optimizer_, GradientDescent)
    assert model.score(X, y) > 0.999
    assert len(model.loss_history_) == model.n_iters_ + 1
    assert model.loss_history_[-1] == pytest.approx(mse(y, model.predict(X)) / 2)


def test_zero_features_can_learn_bias_only():
    model = LinearRegression(n_iters=200, optimizer=GradientDescent(lr=0.1))
    model.fit([[0], [0], [0]], [4, 4, 4])
    assert_array_equal(model.w_, [0])
    assert model.b_ == pytest.approx(4, abs=1e-7)


def test_collinear_features_do_not_require_matrix_inversion():
    X = np.array([[-1, -1], [0, 0], [1, 1]])
    y = np.array([-2, 1, 4])
    model = LinearRegression(n_iters=300, optimizer=GradientDescent(lr=0.1)).fit(X, y)
    assert_allclose(model.predict(X), y, atol=1e-8)


def test_score_can_be_negative():
    model = LinearRegression(n_iters=1).fit([[0], [1]], [0, 1])
    assert model.score([[0], [1]], [100, 101]) < 0


@pytest.mark.parametrize("method", ["predict", "score"])
def test_requires_fit(method):
    args = ([[1]],) if method == "predict" else ([[1], [2]], [1, 2])
    with pytest.raises(RuntimeError, match="call fit first"):
        getattr(LinearRegression(), method)(*args)


@pytest.mark.parametrize("n_iters", [0, -1, 2.5, True, None, "10"])
def test_invalid_iteration_count(n_iters):
    with pytest.raises(ValueError, match="n_iters"):
        LinearRegression(n_iters=n_iters)


@pytest.mark.parametrize("optimizer", ["momentum", 1, object(), GradientDescent])
def test_invalid_optimizer(optimizer):
    with pytest.raises(ValueError, match="optimizer"):
        LinearRegression(optimizer=optimizer)


@pytest.mark.parametrize(
    "X, y",
    [
        ([1, 2], [1, 2]),
        ([[1], [2]], [[1], [2]]),
        ([[1], [2]], [1]),
        (np.empty((0, 1)), []),
        ([[np.nan], [2]], [1, 2]),
        ([[1], [2]], [1, np.inf]),
        ([[1], [2]], ["1", "2"]),
    ],
)
def test_invalid_training_inputs(X, y):
    with pytest.raises(ValueError):
        LinearRegression(n_iters=1).fit(X, y)


@pytest.mark.parametrize("X", [[[1, 2]], [1, 2], [[np.inf]], np.empty((0, 1))])
def test_invalid_prediction_inputs(X):
    model = LinearRegression(n_iters=1).fit([[1], [2]], [3, 5])
    with pytest.raises(ValueError):
        model.predict(X)


def test_score_validates_target_length_and_sample_count():
    model = LinearRegression(n_iters=1).fit([[1], [2]], [3, 5])
    with pytest.raises(ValueError):
        model.score([[1], [2]], [3])
    with pytest.raises(ValueError, match="at least two"):
        model.score([[1]], [3])


def test_refit_resets_weights_history_and_momentum(regression_data):
    X, y = regression_data
    model = LinearRegression(n_iters=20, optimizer=Momentum(lr=0.05)).fit(X, y)
    first_pred, first_history = model.predict(X), model.loss_history_.copy()
    model.fit(X, y)
    assert_array_equal(model.predict(X), first_pred)
    assert_array_equal(model.loss_history_, first_history)
    model.fit(np.column_stack((X, X)), y)
    assert model.w_.shape == (2,)
    assert model.n_features_in_ == 2


def test_supplied_optimizer_is_copied_and_reset(regression_data):
    X, y = regression_data
    opt = Momentum(lr=0.05)
    opt.step({"old": [1]}, {"old": [2]})
    first = LinearRegression(n_iters=10, optimizer=opt).fit(X, y)
    second = LinearRegression(n_iters=10, optimizer=opt).fit(X, y)
    assert first.optimizer_ is not opt
    assert first.optimizer_ is not second.optimizer_
    assert_array_equal(first.predict(X), second.predict(X))
    # The supplied object's existing history is untouched (v = .9*2 + 0).
    assert_allclose(opt.step({"old": [1]}, {"old": [0]})["old"], [0.91])


def test_callback_receives_real_loss_and_parameter_snapshots():
    X, y = np.array([[1.0], [2.0]]), np.array([3.0, 5.0])
    events = []
    model = LinearRegression(n_iters=3, optimizer=GradientDescent(lr=0.1))
    model.fit(X, y, callback=events.append)
    assert [event["epoch"] for event in events] == [0, 1, 2, 3]
    assert_allclose([event["loss"] for event in events], model.loss_history_)
    assert_array_equal(events[0]["w"], [0])
    assert events[0]["b"] == 0
    for event in events:
        pred = X @ event["w"] + event["b"]
        assert event["loss"] == pytest.approx(mse(y, pred) / 2)
    assert_array_equal(events[-1]["w"], model.w_)
    events[-1]["w"][:] = 999
    assert model.w_[0] != 999


def test_callback_cannot_change_training_parameters(regression_data):
    X, y = regression_data

    def callback(event):
        event["w"][:] = 999
        event["b"] = 999

    plain = LinearRegression(n_iters=10).fit(X, y)
    observed = LinearRegression(n_iters=10).fit(X, y, callback=callback)
    assert_array_equal(observed.predict(X), plain.predict(X))


def test_invalid_callback(regression_data):
    with pytest.raises(ValueError, match="callback"):
        LinearRegression().fit(*regression_data, callback="print")


def test_readonly_inputs_are_unchanged(regression_data):
    X, y = regression_data
    before_X, before_y = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    model = LinearRegression(n_iters=10).fit(X, y)
    model.predict(X)
    assert_array_equal(X, before_X)
    assert_array_equal(y, before_y)


def test_divergence_raises_instead_of_publishing_invalid_model():
    model = LinearRegression(n_iters=10, optimizer=GradientDescent(lr=1e200))
    with pytest.raises(FloatingPointError):
        model.fit([[1], [2]], [3, 5])
    with pytest.raises(RuntimeError, match="call fit first"):
        model.predict([[1]])
