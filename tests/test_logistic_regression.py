import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.base import Estimator
from pymlkit.linear_model import LogisticRegression
from pymlkit.linear_model.logistic_regression import _loss_and_grad, _sigmoid
from pymlkit.optimization import GradientDescent, Momentum


def test_first_update_by_hand():
    model = LogisticRegression(n_iters=1, optimizer=GradientDescent(lr=0.1))
    assert model.fit([[-1], [1]], [0, 1]) is model
    assert isinstance(model, Estimator)
    assert_allclose(model.w_, [0.05])
    assert model.b_ == 0
    assert_allclose(model.loss_history_, [np.log(2), 0.6684596480132863])
    assert_allclose(model.predict_proba([[-1], [1]])[:, 1], [0.4875026, 0.5124974])
    assert_array_equal(model.predict([[-1], [1]]), [0, 1])


def test_gradients_match_finite_differences():
    X = np.array([[1, -2], [0, 3], [2, 1]], dtype=float)
    y, w, b = np.array([1, 0, 1]), np.array([0.4, -0.7]), 0.2
    _, grads = _loss_and_grad(X, y, w, b)

    def loss(w, b):
        # Independent probability-form BCE is safe at these moderate scores.
        p = 1 / (1 + np.exp(-(X @ w + b)))
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    eps = 1e-6
    numerical = np.zeros_like(w)
    for j in range(len(w)):
        plus, minus = w.copy(), w.copy()
        plus[j] += eps
        minus[j] -= eps
        numerical[j] = (loss(plus, b) - loss(minus, b)) / (2 * eps)
    assert_allclose(grads["w"], numerical, rtol=1e-7, atol=1e-8)
    assert_allclose(
        grads["b"], (loss(w, b + eps) - loss(w, b - eps)) / (2 * eps),
        rtol=1e-7, atol=1e-8,
    )


def test_extreme_sigmoid_is_finite_and_monotonic():
    with np.errstate(all="raise"):
        p = _sigmoid(np.array([-1000, -2, 0, 2, 1000]))
    assert np.isfinite(p).all()
    assert np.all(np.diff(p) >= 0)
    assert_allclose(p, [0, 0.119202922, 0.5, 0.880797078, 1])


@pytest.mark.parametrize("y, expected", [([0, 1], 0), ([1, 0], 1000)])
def test_extreme_scores_do_not_overflow_or_clip_loss(y, expected):
    X, w = np.array([[-1.0], [1.0]]), np.array([1000.0])
    with np.errstate(all="raise"):
        loss, grads = _loss_and_grad(X, np.array(y), w, 0.0)
    assert loss == pytest.approx(expected)
    assert all(np.isfinite(g).all() for g in grads.values())


@pytest.mark.parametrize("cls", [GradientDescent, Momentum])
def test_converges_and_generalizes(cls, classification_data):
    X, y = classification_data
    model = LogisticRegression(n_iters=400, optimizer=cls(lr=0.05)).fit(X, y)
    assert model.score(X, y) == 1
    assert_array_equal(model.predict([[-3, -1], [1, 3]]), [0, 1])
    assert model.loss_history_[-1] < model.loss_history_[0] * 0.05
    assert np.isfinite(model.loss_history_).all()
    if cls is GradientDescent:
        assert np.all(np.diff(model.loss_history_) <= 1e-14)


@pytest.mark.parametrize("labels", [["fault", "healthy"], [-4, 9], [False, True]])
def test_original_labels_and_probability_column_order(labels):
    y = np.array([labels[1], labels[0], labels[1], labels[0]])
    X = [[2], [-2], [1], [-1]]
    model = LogisticRegression().fit(X, y)
    assert_array_equal(model.classes_, sorted(labels))
    assert_array_equal(model.predict(X), y)
    assert model.predict(X).dtype == y.dtype
    proba = model.predict_proba(X)
    assert proba.shape == (4, 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert_allclose(proba.sum(axis=1), 1)
    assert_array_equal(model.classes_[proba.argmax(axis=1)], y)


def test_tie_at_half_chooses_second_class():
    model = LogisticRegression(n_iters=1).fit([[0], [0]], ["a", "b"])
    assert_array_equal(model.predict_proba([[0]]), [[0.5, 0.5]])
    assert_array_equal(model.predict([[0]]), ["b"])


def test_bias_learns_class_frequency_with_zero_features():
    X, y = np.zeros((4, 1)), [0, 1, 1, 1]
    model = LogisticRegression(n_iters=1000, optimizer=GradientDescent(lr=0.1))
    model.fit(X, y)
    assert_array_equal(model.w_, [0])
    assert model.b_ == pytest.approx(np.log(3), abs=1e-6)
    assert_allclose(model.predict_proba([[0]]), [[0.25, 0.75]], atol=1e-6)


def test_default_optimizer_and_score_bounds(classification_data):
    X, y = classification_data
    model = LogisticRegression().fit(X, y)
    assert isinstance(model.optimizer_, GradientDescent)
    assert model.n_iters_ == 1000
    assert len(model.loss_history_) == 1001
    assert 0 <= model.score(X, [0, 1, 0, 1]) <= 1
    assert model.score(X, y) == 1
    assert model.score(X, 1 - y) == 0


@pytest.mark.parametrize("method", ["predict", "predict_proba", "score"])
def test_requires_fit(method):
    args = ([[1]], [0]) if method == "score" else ([[1]],)
    with pytest.raises(RuntimeError, match="call fit first"):
        getattr(LogisticRegression(), method)(*args)


@pytest.mark.parametrize("n_iters", [0, -1, 2.5, True, None, "10"])
def test_invalid_iteration_count(n_iters):
    with pytest.raises(ValueError, match="n_iters"):
        LogisticRegression(n_iters=n_iters)


@pytest.mark.parametrize("optimizer", ["momentum", 1, object(), GradientDescent])
def test_invalid_optimizer(optimizer):
    with pytest.raises(ValueError, match="optimizer"):
        LogisticRegression(optimizer=optimizer)


@pytest.mark.parametrize("y", [[0, 0, 0], [0, 1, 2], [0.1, 0.2, 0.1]])
def test_rejects_single_class_multiclass_and_continuous_targets(y):
    with pytest.raises(ValueError):
        LogisticRegression().fit([[0], [1], [2]], y)


@pytest.mark.parametrize(
    "X, y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [[0], [1]]),
        ([[1], [2]], [0]),
        (np.empty((0, 1)), []),
        ([[np.nan], [2]], [0, 1]),
        ([[1], [2]], [0, np.inf]),
    ],
)
def test_invalid_training_inputs(X, y):
    with pytest.raises(ValueError):
        LogisticRegression(n_iters=1).fit(X, y)


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
@pytest.mark.parametrize("X", [[[1, 2]], [1, 2], [[np.inf]], np.empty((0, 1))])
def test_invalid_prediction_inputs(method, X):
    model = LogisticRegression(n_iters=1).fit([[-1], [1]], [0, 1])
    with pytest.raises(ValueError):
        getattr(model, method)(X)


def test_score_rejects_misaligned_targets():
    model = LogisticRegression(n_iters=1).fit([[-1], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.score([[-1], [1]], [0])


def test_refit_resets_history_optimizer_and_classes(classification_data):
    X, y = classification_data
    model = LogisticRegression(n_iters=20, optimizer=Momentum(lr=0.05)).fit(X, y)
    first_proba, history = model.predict_proba(X), model.loss_history_.copy()
    model.fit(X, y)
    assert_array_equal(model.predict_proba(X), first_proba)
    assert_array_equal(model.loss_history_, history)
    model.fit([[-1], [1]], ["cold", "hot"])
    assert model.n_features_in_ == 1
    assert_array_equal(model.classes_, ["cold", "hot"])
    assert_array_equal(model.predict([[-1], [1]]), ["cold", "hot"])


def test_optimizer_copy_is_independent(classification_data):
    opt = Momentum(lr=0.05)
    opt.step({"old": [1]}, {"old": [2]})
    first = LogisticRegression(n_iters=5, optimizer=opt).fit(*classification_data)
    second = LogisticRegression(n_iters=5, optimizer=opt).fit(*classification_data)
    assert first.optimizer_ is not opt
    assert first.optimizer_ is not second.optimizer_
    assert_array_equal(first.w_, second.w_)
    assert_allclose(opt.step({"old": [1]}, {"old": [0]})["old"], [0.91])


def test_callback_snapshots_match_losses_and_classes(classification_data):
    X, y = classification_data
    events = []
    model = LogisticRegression(n_iters=3).fit(X, y, callback=events.append)
    assert [event["epoch"] for event in events] == [0, 1, 2, 3]
    assert_allclose([event["loss"] for event in events], model.loss_history_)
    for event in events:
        assert_array_equal(event["classes"], [0, 1])
        p = 1 / (1 + np.exp(-(X @ event["w"] + event["b"])))
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        assert event["loss"] == pytest.approx(loss)
    assert_array_equal(events[-1]["w"], model.w_)
    events[-1]["w"][:] = 999
    events[-1]["classes"][:] = 999
    assert_array_equal(model.classes_, [0, 1])
    assert np.all(model.w_ != 999)


def test_callback_cannot_change_training(classification_data):
    def callback(event):
        event["w"][:] = 999
        event["classes"][:] = 999
        event["b"] = 999

    plain = LogisticRegression(n_iters=10).fit(*classification_data)
    observed = LogisticRegression(n_iters=10).fit(
        *classification_data, callback=callback
    )
    assert_array_equal(observed.w_, plain.w_)
    assert_array_equal(observed.classes_, plain.classes_)
    assert observed.b_ == plain.b_


def test_invalid_callback(classification_data):
    with pytest.raises(ValueError, match="callback"):
        LogisticRegression().fit(*classification_data, callback="print")


def test_readonly_inputs_are_unchanged(classification_data):
    X, y = classification_data
    before_X, before_y = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    model = LogisticRegression(n_iters=10).fit(X, y)
    model.predict_proba(X)
    assert_array_equal(X, before_X)
    assert_array_equal(y, before_y)


def test_extreme_inference_is_stable():
    model = LogisticRegression(n_iters=1, optimizer=GradientDescent(lr=2))
    model.fit([[-1], [1]], [0, 1])
    with np.errstate(all="raise"):
        assert_array_equal(model.predict_proba([[-1000], [1000]]), [[1, 0], [0, 1]])


def test_invalid_refit_keeps_previous_model(classification_data):
    X, y = classification_data
    model = LogisticRegression(n_iters=10).fit(X, y)
    before = model.predict_proba(X)
    with pytest.raises(ValueError):
        model.fit(X, [0, 0, 0, 0])
    assert_array_equal(model.predict_proba(X), before)


def test_nonfinite_scores_raise_before_publishing_model():
    model = LogisticRegression(n_iters=2, optimizer=GradientDescent(lr=1e308))
    with pytest.raises(FloatingPointError):
        model.fit([[-10], [10]], [0, 1])
    with pytest.raises(RuntimeError, match="call fit first"):
        model.predict([[1]])
