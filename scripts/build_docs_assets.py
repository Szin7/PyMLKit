"""Regenerate figure files from recorded measurements, without rerunning models."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    payload = json.loads((ROOT / "benchmarks/results/benchmarks.json").read_text())
    rows = [r for r in payload["results"] if r["status"] == "ok"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#faf9f4",
        }
    )
    output = ROOT / "docs/assets/benchmarks"
    output.mkdir(parents=True, exist_ok=True)
    for algorithm in dict.fromkeys(r["algorithm"] for r in rows):
        selected = [r for r in rows if r["algorithm"] == algorithm]
        datasets = list(dict.fromkeys(r["dataset"] for r in selected))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        x = np.arange(len(datasets))
        for offset, impl, color in [
            (-0.18, "pymlkit", "#a3633e"),
            (0.18, "sklearn", "#567c67"),
        ]:
            group = [
                next(
                    r
                    for r in selected
                    if r["dataset"] == d and r["implementation"] == impl
                )
                for d in datasets
            ]
            axes[0].bar(
                x + offset, [r["value"] for r in group], 0.34, label=impl, color=color
            )
            axes[1].bar(
                x + offset, [r["train_s"] for r in group], 0.34, label=impl, color=color
            )
        for ax in axes:
            ax.set_xticks(
                x, [d.replace("_", " ") for d in datasets], rotation=20, ha="right"
            )
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
        axes[0].set_title(selected[0]["metric"].replace("_", " "))
        axes[1].set_title("Fit time (seconds, logarithmic scale)")
        axes[1].set_yscale("log")
        axes[0].legend(frameon=False)
        fig.suptitle(algorithm.replace("_", " ").title() + " · measured quick profile")
        fig.savefig(output / (algorithm.replace("_", "-") + ".png"), dpi=150)
        plt.close(fig)
    print(f"Generated charts for {len(set(r['algorithm'] for r in rows))} algorithms.")


if __name__ == "__main__":
    main()
