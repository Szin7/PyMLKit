import numpy as np
import pytest
from numpy.testing import assert_array_equal

from pymlkit.metrics import accuracy, f1, mse, precision, r2, recall, rmse

CLASS_METRICS = [accuracy, precision, recall, f1]
ALL_METRICS = CLASS_METRICS + [mse, rmse, r2]


def test_binary_counts_by_hand():
    # TP=2, FP=1, FN=2, TN=1.
    y = [1, 1, 1, 1, 0, 0]
    pred = [1, 1, 0, 0, 1, 0]
    assert accuracy(y, pred) == pytest.approx(1 / 2)
    assert precision(y, pred) == pytest.approx(2 / 3)
    assert recall(y, pred) == pytest.approx(1 / 2)
    assert f1(y, pred) == pytest.approx(4 / 7)


@pytest.mark.parametrize(
    "average, expected",
    [
        ("macro", (4 / 9, 7 / 18, 2 / 5)),
        ("weighted", (11 / 18, 1 / 2, 8 / 15)),
        ("micro", (1 / 2, 1 / 2, 1 / 2)),
    ],
)
def test_multiclass_averages_by_hand(average, expected):
    # Per-class TP=[2,1,0], predicted=[2,3,1], support=[3,2,1].
    y = [0, 0, 0, 1, 1, 2]
    pred = [0, 0, 1, 1, 2, 1]
    for metric, value in zip([precision, recall, f1], expected):
        assert metric(y, pred, average=average) == pytest.approx(value)


@pytest.mark.parametrize("metric", [precision, recall, f1])
def test_string_positive_label(metric):
    assert metric(["yes", "no"], ["yes", "no"], pos_label="yes") == 1.0


def test_select_negative_class_as_positive():
    assert recall([0, 0, 1], [0, 1, 1], pos_label=0) == 0.5


@pytest.mark.parametrize("metric", [precision, recall, f1])
def test_undefined_ratios_are_zero(metric):
    assert metric([0, 0], [0, 0]) == 0.0
    assert metric([1, 1], [0, 0]) == 0.0
    assert metric([0, 0], [1, 1]) == 0.0


def test_predicted_only_class_is_in_macro_average():
    assert f1([0, 0], [0, 1], average="macro") == pytest.approx(1 / 3)
    assert f1([0, 0], [0, 1], average="weighted") == pytest.approx(2 / 3)


def test_regression_by_hand():
    # Squared errors sum to 6, total squared deviation from mean(2) is 8.
    y, pred = [0, 2, 4], [1, 1, 2]
    assert mse(y, pred) == 2.0
    assert rmse(y, pred) == pytest.approx(np.sqrt(2))
    assert r2(y, pred) == 0.25


def test_integer_errors_do_not_wrap():
    assert mse(np.array([0, 255], dtype=np.uint8), [255, 0]) == 65025.0


def test_mean_predictor_and_worse_than_mean(regression_data):
    _, y = regression_data
    assert r2(y, np.full_like(y, y.mean())) == 0.0
    assert r2(y, np.full_like(y, 100)) < 0.0


@pytest.mark.parametrize("value", [3.0, 0.1])
def test_constant_target_policy(value):
    y = [value] * 3
    assert r2(y, y) == 1.0
    assert r2(y, [value + 1] * 3) == 0.0


def test_r2_needs_two_samples():
    with pytest.raises(ValueError, match="at least two"):
        r2([1], [1])


@pytest.mark.parametrize("metric", ALL_METRICS)
@pytest.mark.parametrize(
    "y, pred",
    [
        ([], []),
        (1, 1),
        ([[0], [1]], [0, 1]),
        ([0, 1], [[0], [1]]),
        ([0, 1], [0]),
        ([0, np.nan], [0, 1]),
        ([0, 1], [0, np.inf]),
        ([0, 1j], [0, 1]),
    ],
)
def test_bad_inputs(metric, y, pred):
    with pytest.raises(ValueError):
        metric(y, pred)


@pytest.mark.parametrize("metric", CLASS_METRICS)
def test_classification_rejects_probabilities_and_mixed_label_types(metric):
    with pytest.raises(ValueError, match="discrete labels"):
        metric([0, 1], [0.2, 0.8])
    with pytest.raises(ValueError, match="same label type"):
        metric([0, 1], ["0", "1"])


@pytest.mark.parametrize("metric", [precision, recall, f1])
def test_invalid_averaging_and_positive_label(metric):
    with pytest.raises(ValueError, match="average must"):
        metric([0, 1], [0, 1], average="median")
    with pytest.raises(ValueError, match="multiclass"):
        metric([0, 1, 2], [0, 1, 2])
    with pytest.raises(ValueError, match="not present"):
        metric([2, 3], [2, 3])
    for pos in ([1], None, np.nan, 0.5, "yes"):
        with pytest.raises(ValueError):
            metric([0, 1], [0, 1], pos_label=pos)


@pytest.mark.parametrize("metric", [mse, rmse, r2])
def test_regression_rejects_strings(metric):
    with pytest.raises(ValueError, match="Regression targets"):
        metric(["1", "2"], ["1", "2"])


@pytest.mark.parametrize("metric", CLASS_METRICS)
def test_classification_bounds_and_perfect_score(metric, classification_data):
    _, y = classification_data
    assert metric(y, y) == 1.0
    assert 0 <= metric(y, [0, 1, 1, 0]) <= 1


def test_improving_predictions_reduce_error(regression_data):
    _, y = regression_data
    # Metrics don't train; check their response to progressively smaller errors.
    predictions = [y + 2, y + 1, y]
    for metric in (mse, rmse):
        values = [metric(y, pred) for pred in predictions]
        assert values[0] > values[1] > values[2] == 0.0
    values = [r2(y, pred) for pred in predictions]
    assert values[0] < values[1] < values[2] == 1.0


@pytest.mark.parametrize("metric", ALL_METRICS)
def test_inputs_are_not_mutated(metric):
    y, pred = np.array([0, 1, 1]), np.array([0, 0, 1])
    y.setflags(write=False)
    pred.setflags(write=False)
    result = metric(y, pred)
    assert isinstance(result, float)
    assert_array_equal(y, [0, 1, 1])
    assert_array_equal(pred, [0, 0, 1])
