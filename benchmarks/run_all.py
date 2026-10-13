import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from benchmarks.comparisons import make_model, measure
from benchmarks.datasets import NAMES, load_dataset
from pymlkit.preprocessing import StandardScaler, train_test_split

ROOT = Path(__file__).resolve().parents[1]


def _worker(connection, path, algorithm, implementation, config):
    try:
        with np.load(path) as data, threadpool_limits(limits=1):
            model = make_model(algorithm, implementation, config, data["X_train"])
            result = measure(
                model,
                algorithm,
                data["X_train"],
                data["y_train"],
                data["X_test"],
                data["y_test"],
            )
        connection.send({"status": "ok", **result})
    except Exception as error:
        connection.send(
            {"status": "error", "reason": f"{type(error).__name__}: {error}"}
        )
    finally:
        connection.close()


def markdown(payload):
    lines = [
        "| Dataset | Model | Implementation | Metric | Value | Fit (s) | "
        "Predict (s) | Peak RSS (MiB) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in payload["results"]:
        if row["status"] == "ok":
            lines.append(
                f"| {row['dataset']} | {row['algorithm']} | {row['implementation']} | "
                f"{row['metric']} | {row['value']:.4f} | {row['train_s']:.4f} | "
                f"{row['predict_s']:.5f} | {row['peak_rss_mb']:.1f} |"
            )
        else:
            lines.append(
                f"| {row['dataset']} | {row.get('algorithm', 'dataset')} | "
                f"{row.get('implementation', '—')} | {row['status']} | — | — | — | — |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--datasets", nargs="+", choices=NAMES, default=list(NAMES))
    args = parser.parse_args()
    cap = 1200 if args.profile == "quick" else 5000
    config = {
        "seed": 42,
        "n_iters": 1500,
        "lr": 0.03,
        "n_estimators": 15 if args.profile == "quick" else 50,
        "max_depth": 8,
        "n_neighbors": 5,
        "n_clusters": 3,
    }
    results = []
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "notes": [
            "Single measured run per row; not a statistically robust speed ranking.",
            "Each row runs in a fresh spawned process with one BLAS thread.",
            "Memory is sampled process RSS every 2 ms, including interpreter/imports.",
            "Fit timing excludes loading, splitting and scaling; "
            "prediction excludes scoring.",
            "Same stored split and training-fitted scaling for each pair.",
            "Housing targets are in $100,000 units; "
            "PCA RMSE is per standardized feature.",
            "sklearn uses optimized solvers; numerical equality "
            "and matched iteration counts are not promised.",
            "No row is a fabricated or substituted dataset result.",
        ],
        "results": results,
    }
    output = ROOT / "benchmarks" / "results"
    output.mkdir(exist_ok=True)

    def save():
        (output / "benchmarks.json").write_text(json.dumps(payload, indent=2) + "\n")
        table = markdown(payload)
        (output / "benchmarks.md").write_text(table + "\n")
        readme = ROOT / "README.md"
        content = readme.read_text()
        start, end = "<!-- BENCHMARKS:START -->", "<!-- BENCHMARKS:END -->"
        if start not in content:
            content += f"\n## Measured benchmarks\n\n{start}\n{end}\n"
        before, rest = content.split(start, 1)
        _, after = rest.split(end, 1)
        readme.write_text(before + start + "\n" + table + "\n" + end + after)

    for name in args.datasets:
        print(f"Loading {name}", flush=True)
        try:
            X, y = load_dataset(name, cap, config["seed"])
        except Exception as error:
            results.append(
                {
                    "dataset": name,
                    "status": "unavailable",
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            save()
            print(f"Unavailable: {name}: {error}", flush=True)
            continue
        if name == "california_housing":
            tasks = [("linear_regression", X, y, name)]
        elif name == "blobs":
            tasks = [("kmeans", X, y, name)]
        else:
            tasks = [
                (a, X, y, name)
                for a in ("knn", "decision_tree", "random_forest", "pca")
            ]
            if name == "breast_cancer":
                tasks.append(("logistic_regression", X, y, name))
            if name == "mnist":
                mask = y < 2
                tasks.append(("logistic_regression", X[mask], y[mask], "mnist_0_vs_1"))
        for algorithm, features, labels, dataset in tasks:
            X_train, X_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.25, random_state=config["seed"]
            )
            scaler = StandardScaler().fit(X_train)
            X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
            case = output.parent / "data" / f"split_{dataset}_{algorithm}.npz"
            np.savez(
                case, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test
            )
            digest = hashlib.sha256(X_train.tobytes() + y_train.tobytes()).hexdigest()
            case_config = {**config, "n_components": min(10, X_train.shape[1])}
            for implementation in ("pymlkit", "sklearn"):
                receiver, sender = mp.get_context("spawn").Pipe(duplex=False)
                process = mp.get_context("spawn").Process(
                    target=_worker,
                    args=(sender, case, algorithm, implementation, case_config),
                )
                start_time = time.monotonic()
                process.start()
                sender.close()
                if receiver.poll(180):
                    try:
                        result = receiver.recv()
                    except EOFError:
                        result = {
                            "status": "error",
                            "reason": "Worker exited without result",
                        }
                else:
                    process.terminate()
                    result = {"status": "timeout", "reason": "180 second case limit"}
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join()
                receiver.close()
                row = {
                    "dataset": dataset,
                    "algorithm": algorithm,
                    "implementation": implementation,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": X_train.shape[1],
                    "train_hash": digest,
                    "config": case_config,
                    **result,
                }
                results.append(row)
                save()
                print(
                    f"{dataset}/{algorithm}/{implementation}: {result['status']} "
                    f"({time.monotonic() - start_time:.1f}s)",
                    flush=True,
                )
    save()


if __name__ == "__main__":
    main()
