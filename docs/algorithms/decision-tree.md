# Decision tree

For class proportions p at a node:

$$G(S)=1-\sum_c p_c^2.$$

This is the probability of disagreement between two independently drawn labels from that
node distribution. A pure node has Gini 0. A balanced binary node has Gini 0.5.
A proposed threshold is evaluated using sample-weighted child impurity:

$$G_{split}=\frac{n_L}{n}G(L)+\frac{n_R}{n}G(R).$$

For X=[1,2,3,4,5,6], y=[0,0,0,1,1,1], threshold 2.5 gives weighted impurity 0.25;
threshold 3.5 gives zero. The latter is selected.

## Split search

For each candidate feature I sort rows, move class counts from right to left, and test
distinct adjacent values. A midpoint separates them; if floating-point rounding makes the
midpoint equal the upper endpoint, I use the lower endpoint with the <= routing rule.
Candidates must respect `min_samples_leaf`. Differences under 1e-12 retain the first candidate,
so lower feature index then lower threshold wins ties.

A valid zero-gain split is allowed: XOR needs one before its children can separate classes.
Growth stops at pure nodes, depth/sample limits, or no valid split. An explicit stack avoids
Python recursion limits while preserving a binary tree. A leaf stores class proportions.

```python
from pymlkit.tree import DecisionTree
model = DecisionTree(max_depth=2).fit([[0,0], [0,1], [1,0], [1,1]], [0,1,1,0])
assert model.score([[0,0], [0,1], [1,0], [1,1]], [0,1,1,0]) == 1
```

## Contract and complexity

`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` by default. Root depth is 0.
`max_features` is None, a positive integer, or 'sqrt'. A seeded local generator selects a new
subset at each eligible node; if that subset has no valid split, the node remains a leaf.
Multiclass classification only; Gini only; no pruning. `score` is accuracy.

For node v with n_v rows and m candidate features, split work is
O(m(n_v log n_v + n_v C)). Sum over nodes for total fit cost; highly unbalanced trees cost more.
Tree storage is O(N_nodes*C), plus temporary O(nd+n) growth work. Prediction costs O(h+C)
per row for path height h and probability output. Tests independently enumerate candidate
splits, exercise XOR, check constraints, and probe adjacent floating-point thresholds.

## Measured comparison

![Recorded benchmark comparison](../assets/benchmarks/decision-tree.png)

See the [benchmark protocol](../benchmarking.md) for dataset subsets, solver differences, units, memory sampling, and single-run limitations.
