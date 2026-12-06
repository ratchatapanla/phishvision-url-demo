"""FastAPI routes for URL and screenshot classification."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from inference import ImageTooLarge, ScreenshotClassifier, UrlClassifier

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
URL_RESULTS = ROOT / "url_demo_results_balanced"
IMAGE_RESULTS = ROOT / "results"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_URL_LENGTH = 4096
METRIC_FIELDS = ("accuracy", "recall", "f1", "split_counts")


@asynccontextmanager
async def lifespan(app):
    app.state.url = UrlClassifier(URL_RESULTS)
    app.state.screenshot = None
    if all((IMAGE_RESULTS / name).is_file() for name in ("resnet18.pt", "resnet18_metrics.json")):
        app.state.screenshot = ScreenshotClassifier(IMAGE_RESULTS)
    yield


app = FastAPI(title="PhishVision AI URL Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


class UrlInput(BaseModel):
    url: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html", media_type="text/html")


def screenshot_model(request: Request):
    model = request.app.state.screenshot
    if model is None:
        raise HTTPException(503, "ยังไม่พบไฟล์โมเดลภาพในเครื่อง")
    return model


@app.get("/api/metrics")
def model_metrics(request: Request):
    return {key: request.app.state.url.metrics[key] for key in METRIC_FIELDS}


@app.get("/api/screenshot/metrics")
def screenshot_metrics(request: Request):
    model = screenshot_model(request)
    return {key: model.metrics[key] for key in METRIC_FIELDS}


@app.post("/api/predict")
def predict(payload: UrlInput, request: Request):
    if len(payload.url) > MAX_URL_LENGTH:
        raise HTTPException(422, "URL ต้องมีความยาวไม่เกิน 4,096 ตัวอักษร")
    try:
        return request.app.state.url.classify(payload.url)
    except ValueError:
        raise HTTPException(422, "กรุณาใส่ URL แบบ HTTP หรือ HTTPS ที่ถูกต้อง") from None


@app.post("/api/screenshot")
async def predict_screenshot(request: Request):
    model = screenshot_model(request)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "ไฟล์ภาพต้องมีขนาดไม่เกิน 8 MB")
        data.extend(chunk)
    try:
        return await run_in_threadpool(model.classify, data)
    except ImageTooLarge as error:
        raise HTTPException(413, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
