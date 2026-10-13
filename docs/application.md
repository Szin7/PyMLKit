# Local application

## Start both processes

```bash
python -m pip install -e '.[api,bench]'
python -m uvicorn api.main:app --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000`. Next.js proxies `/api/*` to `API_URL`, defaulting to
`http://127.0.0.1:8000`. Fonts are bundled locally through Fontsource. For production builds,
use `npm run build` then `npm run start`. No hosted deployment is assumed.

The overview renders measured JSON and a Mermaid architecture diagram. Playground experiments
use two standardized features so the decision surface is honest. Iris uses sepal length/width;
Breast Cancer uses mean radius/texture. These are not full-feature benchmark results.

## Streaming contract

`POST /train` accepts a validated configuration and streams SSE frames over the fetch response.
The frontend consumes those frames incrementally; it doesn't wait for a completed fit.

| Event | Meaning |
|---|---|
| session | Stream opened |
| started | A particular implementation began |
| progress | Actual epoch/tree callback, with loss or metric and current surface |
| result | Fitted model, final held-out metric, measured time, model ID |
| error | Fit failed; message is visible in the interface |
| finished | That implementation's worker ended |

Gradient models report initial state and update snapshots, throttled to about 40 UI frames.
KMeans reports center/assignment updates, and forests report completed trees. Tree, KNN, PCA,
and ordinary sklearn estimators report actual start/finish, without fabricated intermediate epochs.
Stop aborts the client stream. Callback-based fits stop at their next callback; an in-progress
non-interruptible reference fit may finish in its worker. Two experiment sessions may run at once.

## Inference

`POST /models/{model_id}/predict` accepts `{"X": [[feature_1, feature_2]]}` in original units.
The stored training scaler is applied before inference. PCA returns projected components;
classifiers also return probabilities and class order. The oldest models expire once 12 are stored.
A restart clears them all. Unknown IDs return 404; incompatible shapes return 422.

The API is a bounded local demonstration: it has no authentication or persistent model store.
Keep it behind localhost/private networking unless you add appropriate deployment controls.
CORS defaults to `http://localhost:3000`; set `PYMLKIT_ORIGINS` for another allowed frontend.
API docs are at `http://localhost:8000/docs`.

## Interface previews

![Playground with measured loss](assets/screenshots/playground.png)

![Same-split race](assets/screenshots/race.png)
