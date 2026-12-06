from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch

from train import Detector
from url_features import FEATURES, url_features

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "url_demo_results_normalized"


@asynccontextmanager
async def lifespan(app):
    checkpoint = torch.load(RESULTS / "mlp.pt", map_location="cpu", weights_only=True)
    stats = checkpoint["preprocessing"]
    if tuple(stats["columns"]) != FEATURES:
        raise RuntimeError("URL model feature order does not match the extractor")
    model = Detector(checkpoint["model"], checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    app.state.model = model.eval()
    app.state.threshold = checkpoint["threshold"]
    app.state.mean = torch.tensor([stats["mean"][key] for key in FEATURES])
    app.state.scale = torch.tensor([stats["scale"][key] for key in FEATURES])
    app.state.metrics = json.loads((RESULTS / "mlp_metrics.json").read_text(encoding="utf-8"))
    yield


app = FastAPI(title="PhishVision AI URL Demo", lifespan=lifespan)


class UrlInput(BaseModel):
    url: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "url_demo.html", media_type="text/html")


@app.get("/api/metrics")
def model_metrics(request: Request):
    metrics = request.app.state.metrics
    return {key: metrics[key] for key in ("accuracy", "recall", "f1", "split_counts")}


@app.post("/api/predict")
def predict(payload: UrlInput, request: Request):
    if len(payload.url) > 4096:
        raise HTTPException(422, "URL ต้องมีความยาวไม่เกิน 4,096 ตัวอักษร")
    try:
        values = url_features(payload.url)
    except ValueError:
        raise HTTPException(422, "กรุณาใส่ URL แบบ HTTP หรือ HTTPS ที่ถูกต้อง") from None
    state = request.app.state
    features = (torch.tensor([values], dtype=torch.float32) - state.mean) / state.scale
    with torch.inference_mode():
        score = state.model(torch.empty(1, 0), features).sigmoid().item()
    return {
        "prediction": "Phishing" if score >= state.threshold else "Legitimate",
        "phishing_score": score,
        "url_length": values[0],
        "path_segments": values[9],
        "entropy": round(values[6], 2),
    }
