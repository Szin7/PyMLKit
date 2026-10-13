import Link from "next/link";
import BenchmarkTable from "@/components/benchmark-table";
import ArchitectureDiagram from "@/components/architecture-diagram";
export default function Home() {
  return (
    <main className="overview">
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">
            <span className="tiny-rule" /> AN ENGINEERING NOTEBOOK, MADE
            INTERACTIVE
          </div>
          <h1>
            Small library.
            <br />
            <span>Nothing hidden.</span>
          </h1>
          <p className="hero-description">
            I wanted to understand what happens between <code>fit()</code> and{" "}
            <code>predict()</code>. So I built the algorithms, tested the math,
            and put their behavior on the screen.
          </p>
          <div className="hero-actions">
            <Link href="/playground" className="button primary">
              Open the laboratory <span>↗</span>
            </Link>
            <Link href="#benchmarks" className="text-button">
              Inspect the measurements ↓
            </Link>
          </div>
          <div className="hero-facts">
            <span>
              <b>07</b> algorithms
            </span>
            <span>
              <b>02</b> swappable optimizers
            </span>
            <span>
              <b>01</b> NumPy core
            </span>
          </div>
        </div>
        <div className="specimen">
          <div className="specimen-top">
            <span>SPECIMEN 001</span>
            <span>LINEAR REGRESSION</span>
          </div>
          <svg
            viewBox="0 0 440 225"
            aria-label="Illustration of a fitted line and residuals"
            role="img"
          >
            <defs>
              <pattern
                id="grid"
                width="36"
                height="36"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M 36 0 L 0 0 0 36"
                  fill="none"
                  stroke="#647465"
                  strokeOpacity=".16"
                  strokeWidth="1"
                />
              </pattern>
            </defs>
            <rect width="440" height="225" fill="url(#grid)" />
            <path d="M32 200 L412 38" stroke="#d89b73" strokeWidth="2" />
            {[
              [60, 176],
              [94, 188],
              [128, 136],
              [170, 155],
              [210, 112],
              [256, 132],
              [288, 81],
              [331, 80],
              [368, 34],
            ].map(([x, y], i) => (
              <g key={i}>
                <line
                  x1={x}
                  y1={y}
                  x2={x}
                  y2={214 - x * 0.426}
                  stroke="#c4b294"
                  strokeOpacity=".5"
                  strokeDasharray="3 3"
                />
                <circle cx={x} cy={y} r="4" fill="#9eb9a4" />
              </g>
            ))}
            <text
              x="306"
              y="196"
              fill="#829187"
              fontSize="10"
              fontFamily="IBM Plex Mono"
            >
              residual = ŷ − y
            </text>
          </svg>
          <div className="specimen-code">
            <span className="code-comment"># one batch, one honest update</span>
            <code>
              r = X @ w + b - y<br />
              dw = X.T @ r / len(y)
              <br />
              params = optimizer.step(params, grads)
            </code>
          </div>
          <div className="specimen-bottom">
            <span>
              <i className="status-dot" /> NumPy, all the way down
            </span>
            <span>ILLUSTRATIVE SKETCH</span>
          </div>
        </div>
      </section>
      <section className="manifesto">
        <div className="section-label">THE REASON /</div>
        <p>
          Using a model is one thing.
          <br />
          <span>Being able to explain every update is another.</span>
        </p>
        <div className="manifesto-aside">
          Small enough to read. Tested against hand-computable examples.
          Compared with established implementations, including the places where
          mine is slower.
        </div>
      </section>
      <section className="chapter" id="benchmarks">
        <div className="chapter-heading">
          <div>
            <div className="eyebrow">01 / MEASUREMENTS</div>
            <h2>Show the numbers.</h2>
          </div>
          <p>
            Accuracy is only part of the story.
            <br />
            Training time, inference time, and memory belong beside it.
          </p>
        </div>
        <BenchmarkTable />
      </section>
      <section className="architecture-section chapter">
        <div>
          <div className="eyebrow">02 / UNDER THE HOOD</div>
          <h2>
            A short path
            <br />
            from math to pixels.
          </h2>
          <p className="muted">
            The algorithm package depends only on NumPy. The API streams
            observed training events. Scikit-learn lives in the comparison
            layer, never in an algorithm.
          </p>
          <Link className="text-button" href="/race">
            Run both implementations ↗
          </Link>
        </div>
        <ArchitectureDiagram />
      </section>
      <section className="closing">
        <div>
          <div className="eyebrow">03 / YOUR TURN</div>
          <h2>
            Move a slider.
            <br />
            Ask a better question.
          </h2>
        </div>
        <Link href="/playground" className="button primary">
          Start an experiment <span>↗</span>
        </Link>
      </section>
    </main>
  );
}
