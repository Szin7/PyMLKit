# Metrics

$$\mathrm{precision}=\frac{TP}{TP+FP},\quad
\mathrm{recall}=\frac{TP}{TP+FN},\quad
F_1=\frac{2TP}{2TP+FP+FN}.$$

`accuracy` is the fraction of exactly matching labels. Precision, recall, and F1 default
to `average='binary', pos_label=1`. Undefined ratios return zero.

| Average | Calculation |
|---|---|
| binary | One positive class |
| macro | Equal mean over observed classes |
| weighted | Mean weighted by true class support |
| micro | Sum counts first, then compute the ratio |

The class set is the union of truth and predictions. Macro F1 averages per-class F1;
it does not combine averaged precision and recall. Micro scores equal accuracy for our
single-label task. Classification metrics cost O(nC) with the explicit class loop.

$$\mathrm{MSE}=\frac1n\sum_i(y_i-\hat y_i)^2,\quad
\mathrm{RMSE}=\sqrt{\mathrm{MSE}}.$$

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.$$

R² needs two samples and can be negative. For constant truth, exact predictions return 1
and any mismatch returns 0. Regression metrics cost O(n). No sample weights, multilabel,
or multioutput averaging are provided.
