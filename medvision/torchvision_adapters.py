"""Local torchvision research models with explicit checkpoint provenance."""
from functools import lru_cache

from PIL import Image

from .adapters import ModelUnavailable
from .registry import ROOT, file_digest, weights_path

BONE_CLASSES = ("Fracture",)
BONE_DISPLAY_THRESHOLD = 0.25
RETINA_CLASSES = ("No DR", "Mild", "Moderate", "Severe", "Proliferative DR")


@lru_cache(maxsize=2)
def _load_model(format_name, path, digest):
    import torch
    from torchvision import models

    # The verified FracAtlas checkpoint includes a TorchVersion in its metadata.
    if format_name == "torchvision_fracture":
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if format_name == "torchvision_fracture":
        if checkpoint.get("kind") != "detector":
            raise ValueError("Unexpected fracture checkpoint")
        cfg = checkpoint["detector_cfg"]
        if cfg["name"] != "fasterrcnn_resnet50_fpn_v2" or cfg["num_classes"] != 2:
            raise ValueError("Unexpected detector architecture")
        model = models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, num_classes=2,
            min_size=cfg.get("min_size", 800), max_size=cfg.get("max_size", 1333),
            box_detections_per_img=cfg.get("detections_per_img", 20),
            box_score_thresh=cfg.get("score_thresh", 0.01))
        model.load_state_dict(checkpoint["model_state"])
    elif format_name == "torchvision_mobilenet_v3":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(RETINA_CLASSES))
        model.load_state_dict(checkpoint)
    else:
        raise ValueError("Unsupported model format")
    return model.eval()


class TorchvisionAdapter:
    def __init__(self, config, root=ROOT):
        self.config, self.root = config, root

    def analyze(self, image):
        path = weights_path(self.config, self.root)
        fmt = self.config.get("format")
        expected = BONE_CLASSES if fmt == "torchvision_fracture" else RETINA_CLASSES
        if not path or self.config.get("classes") != list(expected):
            raise ModelUnavailable("Torchvision checkpoint or class mapping not configured")
        try:
            import torch
            from torchvision.transforms import functional as F

            model = _load_model(fmt, str(path.resolve()), file_digest(path))
            with torch.inference_mode():
                if fmt == "torchvision_fracture":
                    # Match the reference detector's grayscale input, repeated to RGB.
                    x = F.to_tensor(image.convert("L").convert("RGB"))
                    out = model([x])[0]
                    findings = []
                    for box, score, label in zip(out["boxes"], out["scores"], out["labels"]):
                        if int(label) == 1 and float(score) >= BONE_DISPLAY_THRESHOLD:
                            findings.append({"label": BONE_CLASSES[0], "score": float(score),
                                             "box": box.tolist()})
                    return {"task": "detect", "findings": findings,
                            "score_threshold": BONE_DISPLAY_THRESHOLD,
                            "internal_score_floor": float(model.roi_heads.score_thresh)}
                x = F.normalize(F.to_tensor(image.convert("RGB").resize(
                    (224, 224), resample=Image.Resampling.BILINEAR)),
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                logits = model(x.unsqueeze(0))
                if tuple(logits.shape) != (1, len(RETINA_CLASSES)):
                    raise ValueError("Unexpected classifier output")
                scores = logits.softmax(dim=1)[0]
                index = int(scores.argmax())
                return {"task": "classify", "findings": [
                    {"label": RETINA_CLASSES[index], "score": float(scores[index])}]}
        except Exception:
            raise ModelUnavailable("Local torchvision model could not run") from None
