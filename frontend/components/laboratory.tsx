"use client";
import { useEffect, useRef, useState } from "react";
import { getJSON } from "@/lib/api";
import { train } from "@/lib/training-stream";
import {
  algorithms,
  defaultConfig,
  type Config,
  type DataView,
  type RunState,
  type TrainingEvent,
} from "@/lib/types";
import Controls from "./training-controls";
import { LossCurve, ScatterPlot } from "./plots";
const empty = (): RunState => ({ type: "idle", status: "Ready", history: [] });
export default function Laboratory({ race = false }: { race?: boolean }) {
  const [config, setConfig] = useState<Config>({ ...defaultConfig, race });
  const [data, setData] = useState<DataView | null>(null);
  const [loadedKey, setLoadedKey] = useState("");
  const [runs, setRuns] = useState<Record<string, RunState>>({
    pymlkit: empty(),
    sklearn: empty(),
  });
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [clock, setClock] = useState(0);
  const controller = useRef<AbortController | null>(null);
  const key = `${config.dataset}:${config.seed}:${config.n_samples}`;
  useEffect(() => {
    const abort = new AbortController();
    getJSON<DataView>(
      `/datasets/${config.dataset}?seed=${config.seed}&n_samples=${config.n_samples}`,
      abort.signal,
    )
      .then((value) => {
        setData(value);
        setLoadedKey(key);
        setError("");
      })
      .catch((e) => {
        if (!abort.signal.aborted) setError(e.message);
      });
    return () => abort.abort();
  }, [key, config.dataset, config.seed, config.n_samples]);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (!running) return;
    const start = performance.now();
    const timer = setInterval(
      () => setClock((performance.now() - start) / 1000),
      50,
    );
    return () => clearInterval(timer);
  }, [running]);
  const change = (next: Config) => {
    setConfig(next);
    setRuns({ pymlkit: empty(), sklearn: empty() });
  };
  const receive = (event: TrainingEvent) => {
    if (!event.implementation) return;
    setRuns((previous) => {
      const name = event.implementation!,
        old = previous[name] || empty();
      const history =
        event.loss === undefined
          ? old.history
          : [...old.history, { x: event.epoch || 0, y: event.loss }];
      let status = old.status;
      if (event.type === "started") status = "Training";
      if (event.type === "result") status = "Complete";
      if (event.type === "error") status = "Error";
      return { ...previous, [name]: { ...old, ...event, status, history } };
    });
  };
  const run = async () => {
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    setRuns({ pymlkit: empty(), sklearn: empty() });
    setClock(0);
    setError("");
    setRunning(true);
    try {
      await train(config, receive, abort.signal);
    } catch (e) {
      if (!abort.signal.aborted)
        setError(e instanceof Error ? e.message : "Training failed.");
    } finally {
      if (controller.current === abort) setRunning(false);
    }
  };
  const stop = () => {
    controller.current?.abort();
    setRunning(false);
    setRuns((old) =>
      Object.fromEntries(
        Object.entries(old).map(([k, v]) => [
          k,
          { ...v, status: v.status === "Training" ? "Stopped" : v.status },
        ]),
      ),
    );
  };
  const selected = algorithms.find((a) => a.id === config.algorithm)!;
  return (
    <main className="lab-page">
      <div className="lab-heading">
        <div>
          <div className="eyebrow">
            {race ? "02 / REFERENCE COMPARISON" : "01 / INTERACTIVE LABORATORY"}
          </div>
          <h1>
            {race
              ? "Same data. Two implementations."
              : "Watch the math become a model."}
          </h1>
          <p>
            {race
              ? "Identical split. Identical features. Independent fits, running side by side."
              : "Change a parameter. Run an experiment. Follow real updates from NumPy."}
          </p>
        </div>
        <span className="edition">PYMLKIT / V1</span>
      </div>
      {error && (
        <div className="notice" role="alert">
          {error}
        </div>
      )}
      <div className="lab-workspace">
        <aside className="control-panel">
          <Controls config={config} onChange={change} disabled={running} />
          <button
            className="button primary run-button"
            onClick={running ? stop : run}
            disabled={!running && loadedKey !== key}
          >
            {running ? "Stop experiment" : race ? "Start race" : "Train model"}{" "}
            <span>{running ? "■" : "↗"}</span>
          </button>
          <p className="control-note">
            {data && loadedKey === key
              ? `${data.n_train} training rows · ${data.n_test} held out`
              : "Connecting to dataset…"}
          </p>
        </aside>
        <section className="experiment">
          <div className="experiment-bar">
            <span>{selected.name}</span>
            <span className="muted mono">
              {running ? (
                <>
                  <i className="status-dot pulse" /> COMPUTING
                </>
              ) : (
                "READY TO INSPECT"
              )}
            </span>
          </div>
          <div className={`run-panels ${race ? "is-race" : ""}`}>
            {(race ? ["pymlkit", "sklearn"] : ["pymlkit"]).map((name) => {
              const state = runs[name];
              return (
                <article className="run-panel" key={name}>
                  <div className="panel-heading">
                    <span
                      className={`impl ${name === "pymlkit" ? "ours" : ""}`}
                    >
                      {name === "pymlkit" ? "PyMLKit" : "Scikit-learn"}
                    </span>
                    <span className="mono muted">{state.status}</span>
                  </div>
                  <div className="plot-wrap">
                    <ScatterPlot
                      data={loadedKey === key ? data : null}
                      state={state}
                      regression={config.dataset === "linear"}
                    />
                    {!data && (
                      <div className="plot-empty">
                        Start the API to load an experiment.
                      </div>
                    )}
                  </div>
                  <div className="plot-legend">
                    <span>
                      <i className="legend-fill" /> Training
                    </span>
                    <span>
                      <i className="legend-ring" /> Held out
                    </span>
                    <span>
                      {state.projection
                        ? "Principal components"
                        : "Standardized feature space"}
                    </span>
                  </div>
                  <div className="metrics-strip">
                    <div>
                      <small>
                        {state.metric?.replaceAll("_", " ") || "Held-out score"}
                      </small>
                      <strong>
                        {state.value === undefined
                          ? "—"
                          : state.metric === "accuracy"
                            ? (state.value * 100).toFixed(1) + "%"
                            : state.value.toFixed(4)}
                      </strong>
                    </div>
                    <div>
                      <small>
                        {state.status === "Complete"
                          ? "Instrumented fit"
                          : "Elapsed"}
                      </small>
                      <strong>
                        {(state.status === "Complete"
                          ? state.fit_s || 0
                          : state.status === "Training"
                            ? clock
                            : state.elapsed_s || 0
                        ).toFixed(2)}
                        <em>s</em>
                      </strong>
                    </div>
                    <div>
                      <small>
                        {config.algorithm === "random_forest"
                          ? "Trees"
                          : config.algorithm === "pca"
                            ? "Components"
                            : "Update"}
                      </small>
                      <strong>
                        {config.algorithm === "pca" &&
                        state.status === "Complete"
                          ? config.n_components
                          : (state.epoch ?? "—")}
                      </strong>
                    </div>
                  </div>
                  <div className="curve-heading">
                    <span className="section-label">
                      {config.algorithm === "kmeans"
                        ? "INERTIA"
                        : "TRAINING LOSS"}
                    </span>
                    <span className="mono muted">
                      {state.history.at(-1)?.y.toFixed(5) || "—"}
                    </span>
                  </div>
                  <LossCurve history={state.history} />
                  {state.explained_variance && (
                    <p className="caption">
                      Retained variance:{" "}
                      {(
                        state.explained_variance.reduce((a, b) => a + b, 0) *
                        100
                      ).toFixed(1)}
                      %. Projection shown above.
                    </p>
                  )}
                  {state.message && (
                    <p className="notice" role="alert">
                      {state.message}
                    </p>
                  )}
                </article>
              );
            })}
          </div>
          <div className="experiment-footnote">
            <span className="footnote-index">NOTE /</span>
            <p>
              {race
                ? "Reference estimators report their real start and finish; intermediate epochs are shown only where supported. PyMLKit fit time includes callback visualization work, so use the benchmark table for speed comparisons."
                : "Events come from actual training updates. KNN, decision trees, and PCA fit without epochs; their plots update when fitting finishes. Surface colors are model output, not held-out labels."}
            </p>
          </div>
        </section>
      </div>
      <details className="implementation-notes">
        <summary>
          Read this experiment correctly <span>+</span>
        </summary>
        <p>
          Held-out scores are diagnostic feedback, not an unbiased final
          evaluation after repeated tuning. Real-data playgrounds use only the
          two named features; the benchmark uses all features. Moons are
          nonlinear, so a linear logistic boundary will not fit them perfectly.
          Models are held in memory for local inference; the oldest of 12 stored
          models expires.
        </p>
      </details>
    </main>
  );
}
