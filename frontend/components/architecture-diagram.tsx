"use client";
import { useEffect, useRef, useState } from "react";
const diagram = `flowchart TD
  UI["Next.js laboratory"] --> API["FastAPI · live events"]
  API --> CORE["PyMLKit · NumPy"]
  API --> REF["Reference benchmark runner"]
  CORE --> TEST["Hand checks + pytest"]
  REF --> JSON["Measured benchmark JSON"]
  JSON --> UI`;
export default function ArchitectureDiagram() {
  const container = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let alive = true;
    import("mermaid")
      .then(async ({ default: mermaid }) => {
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: "base",
          themeVariables: {
            background: "#141817",
            primaryColor: "#202a26",
            primaryTextColor: "#eeeade",
            primaryBorderColor: "#506354",
            lineColor: "#aa8063",
            fontFamily: "IBM Plex Mono",
            fontSize: "13px",
          },
        });
        const { svg } = await mermaid.render("architecture-graph", diagram);
        if (alive && container.current) container.current.innerHTML = svg;
      })
      .catch(() => {
        if (alive) setError(true);
      });
    return () => {
      alive = false;
    };
  }, []);
  return (
    <div
      className="architecture"
      role="img"
      aria-label="Next.js talks to FastAPI, which runs PyMLKit and reference comparisons; measured JSON feeds the interface."
    >
      <div ref={container} />
      {error && (
        <p>
          Next.js → FastAPI → PyMLKit and reference runner → benchmark JSON.
        </p>
      )}
    </div>
  );
}
