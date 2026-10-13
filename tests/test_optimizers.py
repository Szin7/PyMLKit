import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.optimization import GradientDescent, Momentum

OPTIMIZERS = [GradientDescent, Momentum]


def test_gradient_descent_update_by_hand():
    params = {"w": [1.0, -2.0], "b": 0.5}
    grads = {"w": [2.0, -4.0], "b": -1.0}
    updated = GradientDescent(lr=0.1).step(params, grads)
    assert_allclose(updated["w"], [0.8, -1.6])
    assert_allclose(updated["b"], 0.6)


def test_two_momentum_steps_match_our_derivation():
    opt = Momentum(lr=0.1, beta=0.9)
    params = opt.step({"w": 3.0}, {"w": 6.0})
    assert_allclose(params["w"], 2.4)
    params = opt.step(params, {"w": 4.8})
    assert_allclose(params["w"], 1.38)


def test_weight_and_bias_have_separate_history():
    opt = Momentum(lr=0.1, beta=0.5)
    params = opt.step({"w": [1, 2], "b": 3}, {"w": [2, 4], "b": -2})
    # Reverse the gradient key order; history must follow names, not positions.
    params = opt.step(params, {"b": 1, "w": [0, 2]})
    assert_allclose(params["w"], [0.7, 1.2])
    assert_allclose(params["b"], 3.2)


def test_beta_zero_matches_gradient_descent_over_multiple_steps():
    gd, momentum = GradientDescent(lr=0.1), Momentum(lr=0.1, beta=0)
    p_gd = p_momentum = {"w": np.array([3.0, -2.0]), "b": np.array(1.0)}
    for _ in range(5):
        grads = {name: 2 * p for name, p in p_gd.items()}
        p_gd = gd.step(p_gd, grads)
        p_momentum = momentum.step(p_momentum, grads)
        for name in p_gd:
            assert_array_equal(p_gd[name], p_momentum[name])


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_reset_reproduces_first_step(cls):
    opt = cls(lr=0.1)
    params, grads = {"w": [3.0]}, {"w": [6.0]}
    first = opt.step(params, grads)
    opt.step(first, grads)
    assert opt.reset() is opt
    assert opt.lr == 0.1
    assert_array_equal(opt.step(params, grads)["w"], first["w"])


def test_reset_allows_a_new_parameter_layout():
    opt = Momentum()
    opt.step({"w": [1, 2]}, {"w": [1, 1]})
    opt.reset()
    assert opt.step({"b": 1}, {"b": 1})["b"].shape == ()


@pytest.mark.parametrize("params", [{"w": [1]}, {"b": [1, 2]}])
def test_momentum_rejects_changed_layout_without_reset(params):
    opt = Momentum()
    opt.step({"w": [1, 2]}, {"w": [1, 1]})
    with pytest.raises(ValueError, match="call reset"):
        opt.step(params, params)


def test_optimizer_instances_do_not_share_history():
    first, second = Momentum(lr=0.1), Momentum(lr=0.1)
    first.step({"w": 3}, {"w": 6})
    assert_allclose(second.step({"w": 3}, {"w": 6})["w"], 2.4)


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_quadratic_converges(cls):
    # L(w,b) = ||w||^2 + b^2, with its minimum at (0, 0).
    opt = cls(lr=0.1)
    params = {"w": np.array([3.0, -2.0]), "b": np.array(1.0)}
    losses = [14.0]
    for _ in range(250):
        grads = {name: 2 * p for name, p in params.items()}
        params = opt.step(params, grads)
        losses.append(sum(float(np.sum(p**2)) for p in params.values()))
    assert np.isfinite(losses).all()
    assert losses[1] < losses[0]
    assert losses[-1] < 1e-9
    if cls is GradientDescent:
        assert np.all(np.diff(losses) <= 0)
    # Momentum may overshoot, so its loss needn't decrease at every step.


@pytest.mark.parametrize("cls", OPTIMIZERS)
@pytest.mark.parametrize("lr", [0, -0.1, np.nan, np.inf, True, "0.1", [0.1]])
def test_invalid_learning_rate(cls, lr):
    with pytest.raises(ValueError, match="lr"):
        cls(lr=lr)


@pytest.mark.parametrize("beta", [-0.1, 1, 1.1, np.nan, np.inf, True, "0.9", None])
def test_invalid_momentum_factor(beta):
    with pytest.raises(ValueError, match="beta"):
        Momentum(beta=beta)


@pytest.mark.parametrize("cls", OPTIMIZERS)
@pytest.mark.parametrize(
    "params, grads",
    [
        ({}, {}),
        ([1], [1]),
        ({"w": [1]}, {}),
        ({"w": [1]}, {"b": [1]}),
        ({"w": [1]}, {"w": [1, 2]}),
        ({"w": [[1], [2]]}, {"w": [1, 2]}),
        ({"b": 1}, {"b": [1]}),
        ({"w": []}, {"w": []}),
        ({"w": [np.nan]}, {"w": [1]}),
        ({"w": [1]}, {"w": [np.inf]}),
        ({"w": [1j]}, {"w": [1]}),
        ({"w": [1]}, {"w": ["1"]}),
        ({"w": [True]}, {"w": [1]}),
        ({1: [1]}, {1: [1]}),
        ({"": [1]}, {"": [1]}),
    ],
)
def test_invalid_step_inputs(cls, params, grads):
    with pytest.raises(ValueError):
        cls().step(params, grads)


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_inputs_are_not_mutated_and_outputs_are_independent(cls):
    p, g = np.array([3.0]), np.array([6.0])
    p.setflags(write=False)
    g.setflags(write=False)
    updated = cls().step({"w": p}, {"w": g})["w"]
    assert not np.shares_memory(updated, p)
    assert not np.shares_memory(updated, g)
    updated[:] = 100
    assert_array_equal(p, [3])
    assert_array_equal(g, [6])


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_array_shapes_and_float_output(cls):
    params = {"w": [[1, 2], [3, 4]], "b": 1}
    updated = cls().step(params, params)
    for name in params:
        assert isinstance(updated[name], np.ndarray)
        assert updated[name].dtype == np.float64
        assert updated[name].shape == np.asarray(params[name]).shape


def test_momentum_does_not_keep_a_view_of_gradients():
    opt = Momentum(lr=0.1, beta=0.5)
    grads = {"w": np.array([2.0])}
    params = opt.step({"w": [1.0]}, grads)
    grads["w"][:] = 999
    # Previous velocity is still 2, so zero gradient gives velocity 1.
    assert_allclose(opt.step(params, {"w": [0.0]})["w"], [0.7])


def test_rejected_step_does_not_advance_momentum():
    opt = Momentum(lr=0.1, beta=0.5)
    params = opt.step({"w": [1.0]}, {"w": [2.0]})
    with pytest.raises(ValueError):
        opt.step(params, {"w": [np.nan]})
    assert_allclose(opt.step(params, {"w": [0.0]})["w"], [0.7])


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_overflow_raises_instead_of_returning_infinity(cls):
    with pytest.raises(FloatingPointError):
        cls(lr=2).step({"w": [0.0]}, {"w": [1e308]})


def test_overflow_does_not_advance_momentum():
    opt = Momentum(lr=2, beta=0.5)
    params = opt.step({"w": [1.0]}, {"w": [1.0]})
    with pytest.raises(FloatingPointError):
        opt.step(params, {"w": [1e308]})
    assert_allclose(opt.step(params, {"w": [0.0]})["w"], [-2.0])
