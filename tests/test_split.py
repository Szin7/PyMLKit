from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from pymlkit.preprocessing import train_test_split


@pytest.fixture
def indexed_data():
    ids = np.arange(12)
    return np.column_stack((ids, ids * 10)), ids + 100


def test_ordered_split_by_hand():
    result = train_test_split([[0], [1], [2], [3]], [10, 11, 12, 13], shuffle=False)
    for actual, expected in zip(result, ([[0], [1], [2]], [[3]], [10, 11, 12], [13])):
        assert_array_equal(actual, expected)


def test_fraction_rounds_up():
    X_train, X_test, y_train, y_test = train_test_split(
        [[0], [1], [2], [3], [4]], [0, 1, 2, 3, 4], test_size=0.25, shuffle=False
    )
    assert X_train.shape == (3, 1)
    assert X_test.shape == (2, 1)
    assert_array_equal(y_train, [0, 1, 2])
    assert_array_equal(y_test, [3, 4])


@pytest.mark.parametrize("size", [1, np.int64(1)])
def test_integer_size_is_a_count(size, indexed_data):
    X_train, X_test, _, _ = train_test_split(*indexed_data, test_size=size)
    assert X_train.shape == (11, 2)
    assert X_test.shape == (1, 2)


def test_numpy_float_fraction(indexed_data):
    _, X_test, _, _ = train_test_split(*indexed_data, test_size=np.float64(0.25))
    assert len(X_test) == 3


def test_same_seed_reproduces_split(indexed_data):
    first = train_test_split(*indexed_data, random_state=42)
    second = train_test_split(*indexed_data, random_state=np.int64(42))
    for a, b in zip(first, second):
        assert_array_equal(a, b)


def test_seed_changes_partition(indexed_data):
    first = train_test_split(*indexed_data, random_state=0)[3]
    second = train_test_split(*indexed_data, random_state=1)[3]
    assert set(first) != set(second)


@pytest.mark.parametrize("seed", [None, 0, 42])
def test_partition_keeps_every_row_once_and_labels_aligned(seed, indexed_data):
    X, y = indexed_data
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
    assert set(X_train[:, 0]).isdisjoint(X_test[:, 0])
    assert_array_equal(np.sort(np.concatenate((X_train[:, 0], X_test[:, 0]))), X[:, 0])
    for features, labels in ((X_train, y_train), (X_test, y_test)):
        assert_array_equal(labels, features[:, 0] + 100)
        assert_array_equal(features[:, 1], features[:, 0] * 10)


def test_duplicate_rows_are_not_deduplicated():
    X = [[1], [1], [1], [2]]
    _, _, train_y, test_y = train_test_split(X, [4, 4, 4, 5], random_state=2)
    assert Counter(np.concatenate((train_y, test_y))) == Counter([4, 4, 4, 5])


def test_no_shuffle_ignores_seed(indexed_data):
    first = train_test_split(*indexed_data, shuffle=False, random_state=1)
    second = train_test_split(*indexed_data, shuffle=False, random_state=99)
    for a, b in zip(first, second):
        assert_array_equal(a, b)


def test_global_random_state_is_untouched(indexed_data):
    before = np.random.get_state()
    train_test_split(*indexed_data, random_state=5)
    after = np.random.get_state()
    assert before[0] == after[0]
    assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("shuffle", [True, False])
def test_readonly_inputs_and_independent_outputs(shuffle, indexed_data):
    X, y = indexed_data
    expected_X, expected_y = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    result = train_test_split(X, y, random_state=0, shuffle=shuffle)
    for output, source in zip(result, (X, X, y, y)):
        assert not np.shares_memory(output, source)
        output[:] = -999
    assert_array_equal(X, expected_X)
    assert_array_equal(y, expected_y)


@pytest.mark.parametrize("labels", [["a", "b", "c", "d"], [0.1, 0.2, 0.3, 0.4]])
def test_classification_and_regression_targets(labels):
    _, _, train_y, test_y = train_test_split(
        [[0], [1], [2], [3]], labels, shuffle=False
    )
    assert_array_equal(train_y, labels[:3])
    assert_array_equal(test_y, labels[3:])
    assert train_y.dtype == np.asarray(labels).dtype


def test_smallest_valid_split():
    result = train_test_split([[1], [2]], [3, 4], test_size=1, shuffle=False)
    assert [part.shape for part in result] == [(1, 1), (1, 1), (1,), (1,)]


@pytest.mark.parametrize(
    "size",
    [
        0, -1, 12, 13, 0.0, 1.0, -0.1, np.nan, np.inf,
        True, np.bool_(False), "0.2", None, [0.2],
    ],
)
def test_invalid_test_size(size, indexed_data):
    with pytest.raises(ValueError):
        train_test_split(*indexed_data, test_size=size)


def test_rounded_fraction_cannot_empty_training_set():
    with pytest.raises(ValueError, match="at least one training"):
        train_test_split([[1], [2]], [3, 4], test_size=0.9)


@pytest.mark.parametrize("seed", [-1, 1.5, True, np.bool_(True), "42", [42]])
def test_invalid_seed(seed, indexed_data):
    with pytest.raises(ValueError, match="random_state"):
        train_test_split(*indexed_data, random_state=seed)


@pytest.mark.parametrize("shuffle", [0, 1, "yes", None])
def test_invalid_shuffle(shuffle, indexed_data):
    with pytest.raises(ValueError, match="shuffle"):
        train_test_split(*indexed_data, shuffle=shuffle)


@pytest.mark.parametrize(
    "X, y",
    [
        ([[1]], [1]),
        (np.empty((0, 1)), []),
        ([[1], [2]], [1]),
        ([1, 2], [1, 2]),
        ([[1], [2]], [[1], [2]]),
        ([[np.nan], [2]], [1, 2]),
        ([[1], [2]], [1, np.inf]),
    ],
)
def test_invalid_data(X, y):
    with pytest.raises(ValueError):
        train_test_split(X, y)
