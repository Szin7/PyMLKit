"use client";
import { useEffect, useRef } from "react";
import type { DataView, RunState } from "@/lib/types";
const colors = [
  "#dc996e",
  "#82ae96",
  "#8fa6c8",
  "#d6ba70",
  "#c997b4",
  "#84b8bd",
  "#d8d2c0",
  "#a8a0c7",
  "#bbbf7d",
  "#bf8787",
];
export function ScatterPlot({
  data,
  state,
  regression = false,
}: {
  data: DataView | null;
  state: RunState;
  regression?: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element || !data) return;
    const ctx = element.getContext("2d");
    if (!ctx) return;
    const draw = () => {
      const width = element.clientWidth,
        height = element.clientHeight,
        ratio = window.devicePixelRatio || 1;
      element.width = width * ratio;
      element.height = height * ratio;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.fillStyle = "#111614";
      ctx.fillRect(0, 0, width, height);
      let points = data.points,
        bounds = data.bounds;
      if (state.projection) {
        points = state.projection;
        const xs = points.map((p) => p[0]),
          ys = points.map((p) => p[1]);
        bounds = [
          Math.min(...xs) - 0.5,
          Math.max(...xs) + 0.5,
          Math.min(...ys) - 0.5,
          Math.max(...ys) + 0.5,
        ];
      }
      const pad = 34,
        w = width - pad * 2,
        h = height - pad * 2;
      const px = (x: number) =>
        pad + ((x - bounds[0]) / (bounds[1] - bounds[0])) * w;
      const py = (y: number) =>
        height - pad - ((y - bounds[2]) / (bounds[3] - bounds[2])) * h;
      if (state.surface && !state.projection) {
        const size = data.grid_size,
          lo = Math.min(...state.surface),
          hi = Math.max(...state.surface);
        state.surface.forEach((v, i) => {
          if (state.surface_kind === "classes") {
            ctx.fillStyle =
              colors[Math.abs(Math.round(v)) % colors.length] + "28";
          } else {
            const a =
              state.surface_kind === "probability"
                ? v
                : (v - lo) / (hi - lo || 1);
            ctx.fillStyle = `rgba(${Math.round(100 + 110 * (1 - a))},${Math.round(125 + 35 * a)},${Math.round(85 + 35 * a)},0.24)`;
          }
          ctx.fillRect(
            pad + ((i % size) * w) / size,
            height - pad - ((Math.floor(i / size) + 1) * h) / size,
            w / size + 1,
            h / size + 1,
          );
        });
      }
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#89938722";
      ctx.font = "10px IBM Plex Mono";
      ctx.fillStyle = "#7c8c81";
      for (let i = 0; i <= 4; i++) {
        const x = pad + (i * w) / 4,
          y = pad + (i * h) / 4;
        ctx.beginPath();
        ctx.moveTo(x, pad);
        ctx.lineTo(x, height - pad);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(pad, y);
        ctx.lineTo(width - pad, y);
        ctx.stroke();
        ctx.fillText(
          (bounds[0] + (i * (bounds[1] - bounds[0])) / 4).toFixed(1),
          x - 8,
          height - 12,
        );
      }
      for (let i = 0; i <= 4; i++) {
        const value = bounds[2] + (i * (bounds[3] - bounds[2])) / 4;
        ctx.fillText(value.toFixed(1), 3, py(value) + 3);
      }
      const test = new Set(data.test_ids);
      points.forEach((p, i) => {
        ctx.beginPath();
        ctx.arc(px(p[0]), py(p[1]), test.has(i) ? 3.7 : 3, 0, Math.PI * 2);
        const color = regression
          ? "#d5c9ad"
          : colors[(state.point_labels?.[i] ?? data.labels[i]) % colors.length];
        ctx.fillStyle = color;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2;
        if (test.has(i)) ctx.stroke();
        else ctx.fill();
      });
      state.centers?.forEach((c, i) => {
        const x = px(c[0]),
          y = py(c[1]);
        ctx.strokeStyle = colors[i % colors.length];
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x - 7, y);
        ctx.lineTo(x + 7, y);
        ctx.moveTo(x, y - 7);
        ctx.lineTo(x, y + 7);
        ctx.stroke();
      });
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
  }, [data, state, regression]);
  return (
    <canvas
      ref={canvas}
      className="scatter-canvas"
      role="img"
      aria-label="Data points and the model's current decision surface. Filled points are training rows; hollow points are held out."
    />
  );
}
export function LossCurve({
  history,
}: {
  history: { x: number; y: number }[];
}) {
  if (history.length < 2)
    return (
      <div className="curve-empty">
        {history.length
          ? "Waiting for the next measured update…"
          : "Iterative models reveal their loss here as they learn."}
      </div>
    );
  const width = 600,
    height = 132,
    pad = 34,
    lo = Math.min(...history.map((p) => p.y)),
    hi = Math.max(...history.map((p) => p.y)),
    maxX = Math.max(...history.map((p) => p.x), 1);
  const points = history
    .map(
      (p) =>
        `${pad + (p.x / maxX) * (width - 2 * pad)},${height - pad - ((p.y - lo) / (hi - lo || 1)) * (height - 2 * pad)}`,
    )
    .join(" ");
  return (
    <svg
      className="loss-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Loss from ${history[0].y.toFixed(4)} to ${history.at(-1)!.y.toFixed(4)}`}
    >
      <path
        d={`M${pad} ${pad} V${height - pad} H${width - pad}`}
        fill="none"
        stroke="#344038"
      />
      <g fill="#91a093" fontSize="10" fontFamily="IBM Plex Mono">
        <text x={pad - 5} y={pad + 3} textAnchor="end">
          {hi.toPrecision(2)}
        </text>
        <text x={pad - 5} y={height - pad + 3} textAnchor="end">
          {lo.toPrecision(2)}
        </text>
        <text x={pad} y={height - 14}>
          0
        </text>
        <text x={width - pad} y={height - 14} textAnchor="end">
          {maxX}
        </text>
        <text x={width / 2} y={height - 14} textAnchor="middle">
          Update
        </text>
      </g>
      <polyline fill="none" stroke="#dba079" strokeWidth="2" points={points} />
    </svg>
  );
}
