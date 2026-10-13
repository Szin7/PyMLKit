"use client";
import { useEffect, useState } from "react";
import { getJSON } from "@/lib/api";
import type { BenchmarkReport } from "@/lib/types";
export default function BenchmarkTable() {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [error, setError] = useState("");
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    getJSON<BenchmarkReport>("/benchmarks", controller.signal)
      .then(setReport)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, []);
  if (error)
    return (
      <div className="notice" role="alert">
        {error}
      </div>
    );
  if (!report) return <p className="muted">Loading measured results…</p>;
  const rows = expanded ? report.results : report.results.slice(0, 10);
  return (
    <>
      <div className="table-meta">
        <span>
          <i className="status-dot" /> LIVE FROM BENCHMARK JSON
        </span>
        <span>
          {report.profile || "Not run"} profile ·{" "}
          {report.generated_at
            ? new Date(report.generated_at).toLocaleDateString()
            : "No measurements yet"}
        </span>
      </div>
      {report.results.length === 0 ? (
        <p>
          Run <code>python -m benchmarks.run_all</code> to populate this table.
        </p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model / dataset</th>
                <th>Implementation</th>
                <th>Score</th>
                <th>Fit</th>
                <th>Predict</th>
                <th>Peak RSS</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, i) => (
                <tr
                  key={`${row.dataset}-${row.algorithm}-${row.implementation}-${i}`}
                >
                  <td>
                    <strong>
                      {row.algorithm?.replaceAll("_", " ") || "Dataset"}
                    </strong>
                    <small>
                      {row.dataset.replaceAll("_", " ")} · {row.n_train || "—"}{" "}
                      train / {row.n_test || "—"} test
                    </small>
                  </td>
                  <td>
                    <span
                      className={`impl ${row.implementation === "pymlkit" ? "ours" : ""}`}
                    >
                      {row.implementation || "—"}
                    </span>
                  </td>
                  {row.status === "ok" ? (
                    <>
                      <td>
                        {row.value.toFixed(4)}
                        <small>{row.metric.replaceAll("_", " ")}</small>
                      </td>
                      <td>{row.train_s.toFixed(4)} s</td>
                      <td>{(row.predict_s * 1000).toFixed(2)} ms</td>
                      <td>{row.peak_rss_mb.toFixed(1)} MiB</td>
                    </>
                  ) : (
                    <td colSpan={4} className="muted">
                      {row.status}: {row.reason}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {report.results.length > 10 && (
        <button className="text-button" onClick={() => setExpanded(!expanded)}>
          {expanded
            ? "Show fewer rows"
            : "Explore all " + report.results.length + " measurements"}{" "}
          <span>↗</span>
        </button>
      )}
      <p className="caption">
        One run per row. Same stored split and preprocessing for each pair. RSS
        includes the process and imports; short peaks may fall between 2 ms
        samples. Timing is descriptive, not a universal ranking.
      </p>
    </>
  );
}
