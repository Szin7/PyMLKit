# accuracy = (1/n) sum_i 1[y_i = y_pred_i]
# precision = TP / (TP + FP); recall = TP / (TP + FN)
# F1 = 2 TP / (2 TP + FP + FN)
# MSE = (1/n) sum_i (y_i - y_pred_i)^2; RMSE = sqrt(MSE)
# R^2 = 1 - sum_i (y_i - y_pred_i)^2 / sum_i (y_i - mean(y))^2

import numpy as np

from pymlkit._validation import check_y


def _check_pair(y_true, y_pred, *, numeric=False):
    y_true = np.asarray(y_true)
    n = y_true.shape[0] if y_true.ndim else 0
    y_true = check_y(y_true, n_samples=n, numeric=numeric)
    y_pred = check_y(y_pred, n_samples=n, numeric=numeric)
    if not numeric:
        true_strings = y_true.dtype.kind in "US"
        pred_strings = y_pred.dtype.kind in "US"
        if true_strings != pred_strings:
            raise ValueError("y_true and y_pred must use the same label type.")
        if true_strings:
            y_true, y_pred = y_true.astype(str), y_pred.astype(str)
        else:
            for y in (y_true, y_pred):
                if y.dtype.kind == "f" and np.any(y != np.floor(y)):
                    raise ValueError(
                        "Classification requires discrete labels, not probabilities."
                    )
    return y_true, y_pred


def accuracy(y_true, y_pred):
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _class_scores(y_true, y_pred, *, average, pos_label):
    if average not in ("binary", "macro", "micro", "weighted"):
        raise ValueError("average must be 'binary', 'macro', 'micro', or 'weighted'.")
    y_true, y_pred = _check_pair(y_true, y_pred)
    labels = np.unique(np.concatenate((y_true, y_pred)))
    if average == "binary":
        if len(labels) > 2:
            raise ValueError(
                "Use macro, micro, or weighted averaging for multiclass labels."
            )
        pos = np.asarray(pos_label)
        if pos.ndim != 0 or pos.dtype.kind not in "biufUS":
            raise ValueError("pos_label must be a numeric or string scalar.")
        if (pos.dtype.kind in "US") != (labels.dtype.kind in "US"):
            raise ValueError("pos_label must use the same type as the labels.")
        pos = pos.item() if pos.dtype.kind not in "US" else str(pos.astype(str))
        if isinstance(pos, float) and (not np.isfinite(pos) or pos != np.floor(pos)):
            raise ValueError("pos_label must be a finite discrete label.")
        if len(labels) == 2 and pos not in labels:
            raise ValueError("pos_label is not present in the labels.")
        labels = np.asarray([pos])

    # Count one class at a time. This avoids an n_samples x n_classes matrix.
    tp = np.zeros(len(labels))
    support = np.zeros(len(labels))
    predicted = np.zeros(len(labels))
    for i, label in enumerate(labels):
        actual = y_true == label
        guessed = y_pred == label
        tp[i] = np.count_nonzero(actual & guessed)
        support[i] = np.count_nonzero(actual)
        predicted[i] = np.count_nonzero(guessed)

    if average == "micro":
        tp, support, predicted = tp.sum(), support.sum(), predicted.sum()

    # Direct count form keeps F1 defined even when precision and recall are 0.
    scores = []
    for numerator, denominator in (
        (tp, predicted), (tp, support), (2 * tp, predicted + support)
    ):
        values = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
        )
        if average == "weighted":
            score = np.average(values, weights=support)
        else:
            score = np.mean(values)
        scores.append(float(score))
    return scores


def precision(y_true, y_pred, *, average="binary", pos_label=1):
    """Undefined ratios return 0; multiclass calls need an explicit average."""
    return _class_scores(y_true, y_pred, average=average, pos_label=pos_label)[0]


def recall(y_true, y_pred, *, average="binary", pos_label=1):
    return _class_scores(y_true, y_pred, average=average, pos_label=pos_label)[1]


def f1(y_true, y_pred, *, average="binary", pos_label=1):
    """Average the per-class F1 values, not the averaged precision and recall."""
    return _class_scores(y_true, y_pred, average=average, pos_label=pos_label)[2]


def mse(y_true, y_pred):
    y_true, y_pred = _check_pair(y_true, y_pred, numeric=True)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def r2(y_true, y_pred):
    """May be negative. Constant targets score 1 if exact, otherwise 0."""
    y_true, y_pred = _check_pair(y_true, y_pred, numeric=True)
    if len(y_true) < 2:
        raise ValueError("r2 requires at least two samples.")
    residual = np.sum((y_true - y_pred) ** 2)
    # Check equality before centering: even mean([0.1, 0.1, 0.1]) can round.
    if np.all(y_true == y_true[0]):
        return float(np.array_equal(y_true, y_pred))
    total = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - residual / total)
