"""Independent local YOLO detection and classification adapters."""
from PIL import ImageDraw, ImageFont

from .registry import ROOT, weights_path


class ModelUnavailable(Exception):
    """A configured research model could not be used."""


def _class_names(names):
    if isinstance(names, dict):
        return [names[i] for i in range(len(names))]
    return list(names)


class BaseAdapter:
    task = ""

    def __init__(self, config, root=ROOT):
        self.config = config
        self.root = root

    def _predict(self, image):
        path = weights_path(self.config, self.root)
        if not path or self.config["task"] != self.task:
            raise ModelUnavailable("Model not configured")
        try:
            from ultralytics import YOLO

            model = YOLO(str(path), task=self.task)
            if model.task != self.task or _class_names(model.names) != self.config["classes"]:
                raise ModelUnavailable("Model class mapping or task does not match")
            return model.predict(source=image, device="cpu", save=False, verbose=False)[0]
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("Local model could not run") from None


class DetectionAdapter(BaseAdapter):
    task = "detect"

    def analyze(self, image):
        result = self._predict(image)
        findings = []
        if result.boxes is not None:
            for coords, score, class_id in zip(
                    result.boxes.xyxy.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.cls.cpu().tolist()):
                index = int(class_id)
                if not 0 <= index < len(self.config["classes"]):
                    raise ModelUnavailable("Unexpected class index")
                findings.append({"label": self.config["classes"][index],
                                 "score": float(score), "box": [float(v) for v in coords]})
        return {"task": self.task, "findings": findings}


class ClassificationAdapter(BaseAdapter):
    task = "classify"

    def analyze(self, image):
        result = self._predict(image)
        if result.probs is None:
            raise ModelUnavailable("No classification output")
        index = int(result.probs.top1)
        if not 0 <= index < len(self.config["classes"]):
            raise ModelUnavailable("Unexpected class index")
        return {"task": self.task, "findings": [{
            "label": self.config["classes"][index],
            "score": float(result.probs.top1conf),
        }]}


def analyze(config, image, root=ROOT):
    if config.get("format") == "rfdetr_onnx":
        from .onnx_detector import RFDetrAdapter
        return RFDetrAdapter(config, root).analyze(image)
    if config.get("format") in {"torchvision_fracture", "torchvision_mobilenet_v3"}:
        from .torchvision_adapters import TorchvisionAdapter
        return TorchvisionAdapter(config, root).analyze(image)
    adapter = {"detect": DetectionAdapter, "classify": ClassificationAdapter}.get(config.get("task"))
    if not adapter:
        raise ModelUnavailable("Unsupported task")
    return adapter(config, root).analyze(image)


def draw_detections(image, findings, *, numbered_predictions=False):
    """Draw on a copy. Coordinates are in original-image pixels."""
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()
    for index, finding in enumerate(findings, 1):
        x1, y1, x2, y2 = finding["box"]
        draw.rectangle((x1, y1, x2, y2), outline="#00ddad", width=3)
        label = (f'Pred {index}: {finding["label"]} score {finding["score"]:.3f}' if numbered_predictions
                 else f'{finding["label"]} {finding["score"]:.2f}')
        draw.text((max(0, x1), max(0, y1 - 14)), label, fill="black",
                  stroke_width=1, stroke_fill="white", font=font)
    return output
