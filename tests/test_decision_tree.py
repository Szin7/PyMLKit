import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymlkit.base import Estimator
from pymlkit.tree import DecisionTree
from pymlkit.tree.decision_tree import _best_split, _gini


def _nodes(root):
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        yield node, depth
        if node.feature is not None:
            stack.extend([(node.left, depth + 1), (node.right, depth + 1)])


@pytest.mark.parametrize(
    "counts, expected",
    [([4, 0], 0), ([2, 2], 0.5), ([3, 1], 0.375), ([1, 1, 1], 2/3)],
)
def test_gini_by_hand(counts, expected):
    assert _gini(np.array(counts)) == pytest.approx(expected)


def test_perfect_split_from_derivation():
    X, y = [[1], [2], [3], [4], [5], [6]], [0, 0, 0, 1, 1, 1]
    model = DecisionTree(max_depth=1)
    assert model.fit(X, y) is model
    assert isinstance(model, Estimator)
    root = model.root_
    assert root.feature == 0
    assert root.threshold == 3.5
    assert root.impurity == 0.5
    assert root.left.impurity == root.right.impurity == 0
    assert root.left.n_samples == root.right.n_samples == 3
    assert model.depth_ == 1
    assert model.n_leaves_ == 2
    assert_array_equal(model.predict([[3.5], [3.6]]), [0, 1])
    assert model.score(X, y) == 1


@pytest.mark.parametrize("seed", [0, 7, 19])
def test_count_sweep_matches_exhaustive_weighted_search(seed):
    rng = np.random.default_rng(seed)
    X, y = rng.integers(0, 5, size=(16, 3)), rng.integers(0, 3, size=16)
    candidates = []
    for j in range(3):
        values = np.unique(X[:, j])
        for a, b in zip(values[:-1], values[1:]):
            threshold = (a + b) / 2
            left = X[:, j] <= threshold
            if min(left.sum(), (~left).sum()) < 2:
                continue
            score = 0
            for mask in (left, ~left):
                labels = y[mask]
                proportions = np.array([np.mean(labels == c) for c in range(3)])
                score += len(labels) / len(y) * (1 - np.sum(proportions**2))
            candidates.append(score)
    split = _best_split(X, y, 3, range(3), 2)
    assert split is not None
    assert split[2] == pytest.approx(min(candidates))


def test_zero_gain_split_enables_xor():
    X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
    model = DecisionTree(max_depth=2).fit(X, y)
    assert model.root_.feature == 0
    assert model.root_.left.impurity == model.root_.impurity
    assert model.score(X, y) == 1
    assert model.depth_ == 2
    assert model.n_leaves_ == 4


def test_multiclass_leaf_probabilities():
    model = DecisionTree(max_depth=0).fit([[0], [1], [2], [3]], ["c", "a", "b", "b"])
    assert_array_equal(model.classes_, ["a", "b", "c"])
    assert_allclose(model.predict_proba([[99]]), [[0.25, 0.5, 0.25]])
    assert_array_equal(model.predict([[99]]), ["b"])
    assert model.depth_ == 0 and model.n_leaves_ == 1


def test_multiclass_tree_learns_three_regions():
    model = DecisionTree().fit([[0], [1], [4], [5], [8], [9]], [2, 2, 7, 7, 20, 20])
    assert_array_equal(model.predict([[0.5], [4.5], [8.5]]), [2, 7, 20])
    proba = model.predict_proba([[0.5], [4.5], [8.5]])
    assert_array_equal(proba, np.eye(3))


def test_leaf_vote_tie_uses_sorted_class_order():
    model = DecisionTree().fit([[1], [1]], ["z", "a"])
    assert model.root_.feature is None
    assert_array_equal(model.predict([[1]]), ["a"])


def test_equal_feature_and_threshold_scores_have_deterministic_ties():
    model = DecisionTree(max_depth=1).fit([[0, 0], [1, 1], [2, 2]], [0, 1, 0])
    assert model.root_.feature == 0
    assert model.root_.threshold == 0.5


def test_duplicate_values_stay_together():
    model = DecisionTree().fit([[0], [0], [1], [1]], [0, 1, 1, 1])
    assert model.root_.threshold == 0.5
    assert model.root_.left.n_samples == 2
    assert_allclose(model.predict_proba([[0]]), [[0.5, 0.5]])


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_max_depth_bounds_every_node(limit):
    X, y = np.arange(20).reshape(-1, 1), np.arange(20) % 2
    model = DecisionTree(max_depth=limit).fit(X, y)
    assert max(depth for _, depth in _nodes(model.root_)) <= limit
    assert model.depth_ <= limit


def test_min_samples_leaf_holds_throughout_tree():
    X, y = np.arange(21).reshape(-1, 1), np.arange(21) % 3
    model = DecisionTree(min_samples_leaf=3).fit(X, y)
    leaves = [node for node, _ in _nodes(model.root_) if node.feature is None]
    assert all(node.n_samples >= 3 for node in leaves)
    assert sum(node.n_samples for node in leaves) == len(X)
    assert len(leaves) == model.n_leaves_


def test_min_samples_split_can_stop_root():
    model = DecisionTree(min_samples_split=5).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    assert model.root_.feature is None


def test_min_samples_leaf_can_make_all_splits_invalid():
    model = DecisionTree(min_samples_leaf=2).fit([[0], [0], [0], [1]], [0, 0, 0, 1])
    assert model.root_.feature is None


def test_pure_node_stops_and_preserves_boolean_labels():
    model = DecisionTree().fit([[0], [1]], [True, True])
    assert model.root_.feature is None
    assert model.predict([[99]]).dtype == np.dtype(bool)
    assert_array_equal(model.predict_proba([[99]]), [[1]])


def test_single_training_sample():
    model = DecisionTree().fit([[1]], [42])
    assert_array_equal(model.predict([[2]]), [42])


@pytest.mark.parametrize("a, b", [(1e308, 1.5e308), (1.0, np.nextafter(1.0, 2.0))])
def test_threshold_handles_large_and_adjacent_floats(a, b):
    model = DecisionTree().fit([[a], [b]], [0, 1])
    assert np.isfinite(model.root_.threshold)
    assert a <= model.root_.threshold < b
    assert_array_equal(model.predict([[a], [b]]), [0, 1])


def test_feature_subsampling_is_reproducible_and_local():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    before = np.random.get_state()
    first = DecisionTree(max_features="sqrt", random_state=42).fit(X, y)
    second = DecisionTree(max_features=2, random_state=42).fit(X, y)
    after = np.random.get_state()
    assert first.max_features_ == 2
    def signature(model):
        return [(n.feature, n.threshold) for n, _ in _nodes(model.root_)]

    assert signature(first) == signature(second)
    assert_array_equal(first.predict_proba(X), second.predict_proba(X))
    assert before[0] == after[0]
    assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_one_candidate_feature_is_actually_respected():
    # With duplicated useful features, the seeded selection alone chooses the root.
    X = np.column_stack([np.arange(4)] * 4)
    for seed in (0, 1, 2):
        expected = np.random.default_rng(seed).choice(4, 1, replace=False)[0]
        model = DecisionTree(max_features=1, random_state=seed).fit(X, [0, 0, 1, 1])
        assert model.root_.feature == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": -1}, {"max_depth": True}, {"max_depth": 1.5},
        {"min_samples_split": 1}, {"min_samples_split": True},
        {"min_samples_leaf": 0}, {"min_samples_leaf": 1.5},
        {"max_features": 0}, {"max_features": True}, {"max_features": 0.5},
        {"max_features": "log2"}, {"random_state": -1}, {"random_state": True},
    ],
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        DecisionTree(**kwargs)


def test_too_many_candidate_features():
    with pytest.raises(ValueError, match="cannot exceed"):
        DecisionTree(max_features=2).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize(
    "X, y",
    [
        ([1, 2], [0, 1]), ([[1], [2]], [[0], [1]]), ([[1], [2]], [0]),
        (np.empty((0, 1)), []), ([[np.nan], [2]], [0, 1]),
        ([[1], [2]], [0, np.inf]), ([[1], [2]], [0.2, 0.8]),
    ],
)
def test_invalid_training_data(X, y):
    with pytest.raises(ValueError):
        DecisionTree().fit(X, y)


@pytest.mark.parametrize("method", ["predict", "predict_proba", "score"])
def test_requires_fit(method):
    args = ([[1]], [0]) if method == "score" else ([[1]],)
    with pytest.raises(RuntimeError, match="call fit first"):
        getattr(DecisionTree(), method)(*args)


@pytest.mark.parametrize("X", [[[1, 2]], [1, 2], [[np.inf]], np.empty((0, 1))])
def test_invalid_prediction_data(X):
    model = DecisionTree().fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.predict_proba(X)


def test_score_bounds_and_target_validation(classification_data):
    X, y = classification_data
    model = DecisionTree().fit(X, y)
    assert model.score(X, y) == 1
    assert model.score(X, 1 - y) == 0
    assert 0 <= model.score(X, [0, 1, 0, 1]) <= 1
    with pytest.raises(ValueError):
        model.score(X, [0])


def test_readonly_inputs_and_no_retained_training_views(classification_data):
    X, y = classification_data
    query, labels = X.copy(), y.copy()
    X.setflags(write=False)
    y.setflags(write=False)
    model = DecisionTree().fit(X, y)
    assert_array_equal(X, query)
    assert_array_equal(y, labels)
    X.setflags(write=True)
    y.setflags(write=True)
    X[:] = 999
    y[:] = 999
    assert_array_equal(model.predict(query), labels)


def test_refit_replaces_tree_classes_and_feature_count():
    model = DecisionTree().fit([[0], [1]], [0, 1])
    previous = model.root_
    model.fit([[1, 2], [3, 4]], ["a", "b"])
    assert model.root_ is not previous
    assert model.n_features_in_ == 2
    assert_array_equal(model.predict([[1, 2], [3, 4]]), ["a", "b"])


def test_invalid_refit_keeps_previous_tree():
    model = DecisionTree().fit([[0], [1]], [0, 1])
    root = model.root_
    with pytest.raises(ValueError):
        model.fit([[1], [2]], [0.2, 0.8])
    assert model.root_ is root
