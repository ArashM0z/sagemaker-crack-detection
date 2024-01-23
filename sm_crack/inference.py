"""SageMaker inference-container entrypoint."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from sm_crack.train import build_model


TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def model_fn(model_dir: str) -> torch.nn.Module:
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(Path(model_dir) / "model.pth", map_location="cpu"))
    model.eval()
    return model


def input_fn(body: bytes, content_type: str) -> torch.Tensor:
    if content_type in ("image/jpeg", "image/png"):
        img = Image.open(io.BytesIO(body)).convert("RGB")
        return TF(img).unsqueeze(0)
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data: torch.Tensor, model: torch.nn.Module) -> dict:
    with torch.no_grad():
        logits = model(input_data).squeeze(-1)
        prob = float(torch.sigmoid(logits).item())
    return {"crack_probability": prob, "predicted_class": "cracked" if prob > 0.5 else "intact"}


def output_fn(prediction: dict, accept: str) -> bytes:
    return json.dumps(prediction).encode("utf-8")
