import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.datasets import CATALOG, prepare_dataset, public_dataset
from api.schemas import Dataset, PredictRequest, TrainRequest
from api.training import SLOTS, get_model, training_stream

app = FastAPI(title="PyMLKit laboratory", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("PYMLKIT_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results/benchmarks.json"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/datasets")
def datasets():
    return CATALOG


@app.get("/datasets/{name}")
def dataset(
    name: Dataset,
    seed: int = Query(42, ge=0, le=2147483647),
    n_samples: int = Query(240, ge=40, le=600),
):
    return public_dataset(prepare_dataset(name, n_samples, seed))


@app.get("/benchmarks")
def benchmarks():
    if not RESULTS.exists():
        return {"schema_version": 1, "status": "not_run", "results": []}
    return json.loads(RESULTS.read_text())


@app.post("/train")
def train(request: TrainRequest):
    if not SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Two sessions are already running. Try again shortly.")
    try:
        data = prepare_dataset(request.dataset, request.n_samples, request.seed)
    except Exception:
        SLOTS.release()
        raise
    return StreamingResponse(
        training_stream(request, data),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/models/{model_id}/predict")
def predict(model_id: str, request: PredictRequest):
    entry = get_model(model_id)
    if entry is None:
        raise HTTPException(404, "Model expired or unknown; train it again.")
    model, scaler, algorithm = entry
    try:
        X = scaler.transform(request.X)
        if algorithm == "pca":
            return {"projection": model.transform(X).tolist()}
        result = {"predictions": model.predict(X).tolist()}
        if hasattr(model, "predict_proba"):
            result["probabilities"] = model.predict_proba(X).tolist()
            result["classes"] = model.classes_.tolist()
        return result
    except (ValueError, FloatingPointError) as error:
        raise HTTPException(422, str(error)) from error
