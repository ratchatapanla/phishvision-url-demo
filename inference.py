"""Load the trained checkpoints and make local predictions."""

from io import BytesIO
from pathlib import Path
import json

from PIL import Image, UnidentifiedImageError
import torch

from models import Detector, screenshot_transform
from url_features import FEATURES, url_features

SUPPORTED_IMAGES = ("PNG", "JPEG", "WEBP")
MAX_IMAGE_PIXELS = 24_000_000


class ImageTooLarge(ValueError):
    pass


def load_artifacts(directory: Path, name: str, architecture: str):
    checkpoint = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
    if checkpoint["model"] != architecture:
        raise RuntimeError(f"Checkpoint {name} must use {architecture}")
    model = Detector(architecture, checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    metrics = json.loads((directory / f"{name}_metrics.json").read_text(encoding="utf-8"))
    return model.eval(), checkpoint, metrics


def prediction(score, threshold):
    return {
        "prediction": "Phishing" if score >= threshold else "Legitimate",
        "phishing_score": score,
    }


class UrlClassifier:
    def __init__(self, directory: Path):
        self.model, checkpoint, self.metrics = load_artifacts(directory, "mlp", "mlp")
        self.threshold = checkpoint["threshold"]
        stats = checkpoint["preprocessing"]
        if tuple(stats["columns"]) != FEATURES:
            raise RuntimeError("URL model feature order does not match the extractor")
        self.mean = torch.tensor([stats["mean"][key] for key in FEATURES])
        self.scale = torch.tensor([stats["scale"][key] for key in FEATURES])

    @torch.inference_mode()
    def classify(self, url):
        values = url_features(url)
        features = (torch.tensor([values], dtype=torch.float32) - self.mean) / self.scale
        score = self.model(torch.empty(1, 0), features).sigmoid().item()
        return {
            **prediction(score, self.threshold),
            "url_length": values[0],
            "path_segments": values[9],
            "entropy": round(values[6], 2),
        }


class ScreenshotClassifier:
    def __init__(self, directory: Path):
        self.model, checkpoint, self.metrics = load_artifacts(directory, "resnet18", "resnet18")
        self.threshold = checkpoint["threshold"]
        self.transform = screenshot_transform()

    @torch.inference_mode()
    def classify(self, data):
        try:
            with Image.open(BytesIO(data), formats=SUPPORTED_IMAGES) as source:
                width, height = source.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise ImageTooLarge("ภาพต้องมีขนาดไม่เกิน 24 ล้านพิกเซล")
                image = self.transform(source.convert("RGB")).unsqueeze(0)
        except Image.DecompressionBombError:
            raise ImageTooLarge("ภาพมีขนาดใหญ่เกินไป") from None
        except (UnidentifiedImageError, OSError):
            raise ValueError("เปิดภาพไม่ได้ กรุณาใช้ไฟล์ PNG, JPEG หรือ WebP") from None
        score = self.model(image, torch.empty(1, 0)).sigmoid().item()
        return {**prediction(score, self.threshold), "width": width, "height": height}
