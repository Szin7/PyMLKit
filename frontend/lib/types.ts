export type Algorithm =
  | "linear_regression"
  | "logistic_regression"
  | "knn"
  | "decision_tree"
  | "random_forest"
  | "kmeans"
  | "pca";
export type DatasetId = "moons" | "blobs" | "linear" | "iris" | "breast_cancer";
export type Config = {
  algorithm: Algorithm;
  dataset: DatasetId;
  seed: number;
  n_samples: number;
  n_iters: number;
  lr: number;
  optimizer: string;
  n_neighbors: number;
  max_depth: number;
  n_estimators: number;
  n_clusters: number;
  n_components: number;
  race: boolean;
};
export type DataView = {
  points: number[][];
  labels: number[];
  test_ids: number[];
  bounds: number[];
  grid_size: number;
  n_train: number;
  n_test: number;
};
export type TrainingEvent = {
  type: string;
  implementation?: string;
  epoch?: number;
  loss?: number;
  metric?: string;
  value?: number;
  surface?: number[];
  surface_kind?: string;
  centers?: number[][];
  point_labels?: number[];
  projection?: number[][];
  explained_variance?: number[];
  elapsed_s?: number;
  fit_s?: number;
  model_id?: string;
  message?: string;
};
export type RunState = TrainingEvent & {
  status: string;
  history: { x: number; y: number }[];
};
export type BenchmarkRow = {
  dataset: string;
  algorithm: string;
  implementation: string;
  status: string;
  metric: string;
  value: number;
  train_s: number;
  predict_s: number;
  peak_rss_mb: number;
  reason?: string;
  n_train: number;
  n_test: number;
};
export type BenchmarkReport = {
  generated_at?: string;
  profile?: string;
  results: BenchmarkRow[];
  notes?: string[];
};
export const algorithms: { id: Algorithm; name: string; short: string }[] = [
  {
    id: "linear_regression",
    name: "Linear regression",
    short: "Fit a continuous target",
  },
  {
    id: "logistic_regression",
    name: "Logistic regression",
    short: "Learn a binary boundary",
  },
  { id: "knn", name: "K-nearest neighbors", short: "Let nearby points vote" },
  {
    id: "decision_tree",
    name: "Decision tree",
    short: "Split by Gini impurity",
  },
  {
    id: "random_forest",
    name: "Random forest",
    short: "Average bootstrapped trees",
  },
  { id: "kmeans", name: "KMeans", short: "Move centers, assign clusters" },
  { id: "pca", name: "PCA", short: "Find directions of variance" },
];
export const defaultConfig: Config = {
  algorithm: "logistic_regression",
  dataset: "moons",
  seed: 42,
  n_samples: 240,
  n_iters: 200,
  lr: 0.05,
  optimizer: "gd",
  n_neighbors: 5,
  max_depth: 5,
  n_estimators: 12,
  n_clusters: 3,
  n_components: 2,
  race: false,
};
