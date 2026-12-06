import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import resnet50

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
torch.set_num_threads(2)

with open(MODEL_DIR / "classes.json") as f:
    CLASSES = json.load(f)
with open(MODEL_DIR / "metrics.json") as f:
    METRICS = json.load(f)

net = resnet50(weights=None)
net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
net.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu"))
net.eval()

TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)


@app.get("/accuracy")
def accuracy():
    return jsonify({
        "accuracy": METRICS["accuracy"],
        "model_version": METRICS["model_version"],
        "trained_on_batch": METRICS["trained_on_batch"],
        "gpus": METRICS["gpus"],
        "train_minutes": METRICS["train_minutes"],
        "student_id": METRICS["student_id"],
    })


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "send a multipart form field named 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "could not read the uploaded file as an image"}), 400
    with torch.no_grad():
        probs = torch.softmax(net(TF(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return jsonify({"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)