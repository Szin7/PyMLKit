import { algorithms, type Config, type DatasetId } from "@/lib/types";
const datasets: { id: DatasetId; name: string; detail: string }[] = [
  { id: "moons", name: "Two moons", detail: "Synthetic binary classification" },
  { id: "blobs", name: "Three islands", detail: "Synthetic three-class blobs" },
  { id: "linear", name: "Noisy plane", detail: "Synthetic regression" },
  { id: "iris", name: "Iris · 2 features", detail: "Sepal length and width" },
  {
    id: "breast_cancer",
    name: "Breast Cancer · 2 features",
    detail: "Mean radius and texture",
  },
];
function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="slider-label">
      <span>
        {label}
        <output>{value}</output>
      </span>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <small>
        {min}
        <span>{max}</span>
      </small>
    </label>
  );
}
export default function Controls({
  config,
  onChange,
  disabled,
}: {
  config: Config;
  onChange: (c: Config) => void;
  disabled: boolean;
}) {
  const set = (key: keyof Config, value: string | number) =>
    onChange({ ...config, [key]: value });
  const available = datasets.filter((d) =>
    config.algorithm === "linear_regression"
      ? d.id === "linear"
      : config.algorithm === "logistic_regression"
        ? ["moons", "breast_cancer"].includes(d.id)
        : config.algorithm === "pca" || d.id !== "linear",
  );
  return (
    <fieldset disabled={disabled} className="controls">
      <div className="section-label">01 / EXPERIMENT</div>
      <label>
        Algorithm
        <select
          aria-label="Algorithm"
          value={config.algorithm}
          onChange={(e) => {
            const algorithm = e.target.value as Config["algorithm"];
            let dataset = config.dataset;
            if (algorithm === "linear_regression") dataset = "linear";
            else if (
              algorithm === "logistic_regression" &&
              !["moons", "breast_cancer"].includes(dataset)
            )
              dataset = "moons";
            else if (algorithm !== "pca" && dataset === "linear")
              dataset = "moons";
            onChange({ ...config, algorithm, dataset });
          }}
        >
          {algorithms.map((a) => (
            <option key={a.id} value={a.id}>
              {a.name}
            </option>
          ))}
        </select>
      </label>
      <label>
        Dataset
        <select
          aria-label="Dataset"
          value={config.dataset}
          onChange={(e) => set("dataset", e.target.value)}
        >
          {available.map((d) => (
            <option value={d.id} key={d.id}>
              {d.name}
            </option>
          ))}
        </select>
      </label>
      <p className="control-note">
        {datasets.find((d) => d.id === config.dataset)?.detail}. Plots use two
        standardized features.
      </p>
      <div className="section-label control-section">02 / PARAMETERS</div>
      {["linear_regression", "logistic_regression", "kmeans"].includes(
        config.algorithm,
      ) && (
        <Slider
          label="Iterations"
          value={config.n_iters}
          min={10}
          max={800}
          step={10}
          onChange={(v) => set("n_iters", v)}
        />
      )}
      {["linear_regression", "logistic_regression"].includes(
        config.algorithm,
      ) && (
        <>
          <Slider
            label="Learning rate"
            value={config.lr}
            min={0.005}
            max={0.3}
            step={0.005}
            onChange={(v) => set("lr", Number(v.toFixed(3)))}
          />
          <label>
            Optimizer
            <select
              value={config.optimizer}
              onChange={(e) => set("optimizer", e.target.value)}
            >
              <option value="gd">Gradient descent</option>
              <option value="momentum">Momentum · β 0.9</option>
            </select>
          </label>
        </>
      )}
      {config.algorithm === "knn" && (
        <Slider
          label="Neighbors"
          value={config.n_neighbors}
          min={1}
          max={25}
          onChange={(v) => set("n_neighbors", v)}
        />
      )}
      {["decision_tree", "random_forest"].includes(config.algorithm) && (
        <Slider
          label="Maximum depth"
          value={config.max_depth}
          min={1}
          max={12}
          onChange={(v) => set("max_depth", v)}
        />
      )}
      {config.algorithm === "random_forest" && (
        <Slider
          label="Trees"
          value={config.n_estimators}
          min={1}
          max={30}
          onChange={(v) => set("n_estimators", v)}
        />
      )}
      {config.algorithm === "kmeans" && (
        <Slider
          label="Clusters"
          value={config.n_clusters}
          min={2}
          max={8}
          onChange={(v) => set("n_clusters", v)}
        />
      )}
      {config.algorithm === "pca" && (
        <Slider
          label="Components"
          value={config.n_components}
          min={1}
          max={2}
          onChange={(v) => set("n_components", v)}
        />
      )}
      <div className="section-label control-section">03 / REPRODUCIBILITY</div>
      <label>
        Random seed
        <input
          type="number"
          min={0}
          max={2147483647}
          value={config.seed}
          onChange={(e) =>
            set(
              "seed",
              Math.max(0, Math.min(2147483647, Number(e.target.value))),
            )
          }
        />
      </label>
      <p className="control-note">
        75% training / 25% held out.
        <br />
        Scaling is fitted on training rows only.
      </p>
    </fieldset>
  );
}
