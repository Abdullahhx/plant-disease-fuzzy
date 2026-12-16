"""FastAPI backend.

Run from the repo root:
    .venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000

Endpoints:
    GET  /health        -> is the model loaded?
    POST /predict       -> multipart field "file" (JPG/PNG, max 5 MB) -> PredictResponse
    GET  /fuzzy/config  -> membership functions + rules (for the frontend charts)
    GET  /docs          -> interactive Swagger page (FastAPI built-in)
"""
from contextlib import asynccontextmanager

from src import pipeline  # sets TF env flags before TensorFlow is imported

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

import config
from backend.schemas import HealthResponse, PredictResponse
from src import fuzzy_severity

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up, not on every request.
    predictor = pipeline.Predictor()
    predictor.warm_up()
    state["predictor"] = predictor
    state["fuzzy_config"] = fuzzy_severity.fuzzy_config()
    yield
    state.clear()


app = FastAPI(title="Plant Leaf Disease Detector + Fuzzy Severity", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    p = state.get("predictor")
    return {"status": "ok", "model_loaded": p is not None,
            "num_classes": len(p.class_names) if p else 0}


@app.get("/fuzzy/config")
def fuzzy_config():
    return state.get("fuzzy_config") or fuzzy_severity.fuzzy_config()


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if file.content_type not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(400, f"Unsupported file type '{file.content_type}'. Upload a JPG or PNG image.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(400, f"File too large. Maximum size is {config.MAX_UPLOAD_MB} MB.")
    if not data:
        raise HTTPException(400, "Empty file.")

    try:
        # TensorFlow work is CPU-heavy: run it off the event loop.
        return await run_in_threadpool(state["predictor"].predict, data)
    except ValueError as exc:  # unreadable image
        raise HTTPException(400, str(exc)) from exc
