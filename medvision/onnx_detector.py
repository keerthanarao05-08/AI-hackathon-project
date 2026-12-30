"""Local RF-DETR-S inference following the upstream ONNX model card."""
from functools import lru_cache

import numpy as np
from PIL import Image

from .adapters import ModelUnavailable
from .registry import ROOT, weights_path


CLASSES = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltrate",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
)
RESOLUTION = 576
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_THRESHOLD = 0.25  # Default in the author's reference demo.


def preprocess(image):
    """RGB, bilinear square resize, ImageNet normalization, NCHW float32."""
    image = image.convert("RGB").resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def decode_outputs(dets, labels, image_size, threshold=DEFAULT_THRESHOLD):
    """Decode normalized cxcywh and per-class logits, ignoring the extra logit."""
    dets, labels = np.asarray(dets), np.asarray(labels)
    if (dets.ndim != 3 or dets.shape[0] != 1 or dets.shape[2] != 4
            or labels.ndim != 3 or labels.shape[:2] != dets.shape[:2]
            or labels.shape[2] != len(CLASSES) + 1):
        raise ValueError("Unexpected RF-DETR output shapes")
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid score threshold")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image size")
    logits = labels[0, :, :len(CLASSES)]
    # Stable sigmoid, as in the upstream demo. RF-DETR does not use NMS here.
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
    findings = []
    for box, row, raw in zip(dets[0], scores, logits):
        if not np.isfinite(box).all() or not np.isfinite(raw).all():
            continue
        index = int(np.argmax(row))
        score = float(row[index])
        if score < threshold:
            continue
        cx, cy, w, h = map(float, box)
        x1, y1 = max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height)
        x2, y2 = min(float(width), (cx + w / 2) * width), min(float(height), (cy + h / 2) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        findings.append({"label": CLASSES[index], "score": score, "box": [x1, y1, x2, y2]})
    return sorted(findings, key=lambda item: item["score"], reverse=True)


@lru_cache(maxsize=2)
def _session(path, digest):
    # The digest is part of the cache key so a replaced checkpoint is reloaded.
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    if ([x.name for x in session.get_inputs()] != ["input"]
            or [x.name for x in session.get_outputs()] != ["dets", "labels"]):
        raise ValueError("Unexpected RF-DETR graph interface")
    return session


class RFDetrAdapter:
    def __init__(self, config, root=ROOT):
        self.config = config
        self.root = root

    def analyze(self, image):
        from .registry import file_digest

        path = weights_path(self.config, self.root)
        if not path or self.config.get("classes") != list(CLASSES):
            raise ModelUnavailable("RF-DETR checkpoint or class mapping not configured")
        try:
            session = _session(str(path.resolve()), file_digest(path))
            dets, labels = session.run(["dets", "labels"], {"input": preprocess(image)})
            findings = decode_outputs(dets, labels, image.size)
        except Exception:
            raise ModelUnavailable("Local RF-DETR inference could not run") from None
        return {"task": "detect", "findings": findings}
