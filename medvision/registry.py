"""Read local model metadata and evaluation artifacts."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECIALTIES = {
    "orthopedics": "Orthopedics",
    "pulmonology": "Pulmonology",
    "ophthalmology": "Ophthalmology",
}


def load_registry(path=ROOT / "model_registry.json"):
    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data.get("models"), list):
        raise ValueError("Registry must contain a models list")
    seen = set()
    for model in data["models"]:
        if (model.get("specialty") not in SPECIALTIES or
                model.get("task") not in {"detect", "classify"} or
                not model.get("id") or model["id"] in seen):
            raise ValueError("Invalid or duplicate model entry")
        seen.add(model["id"])
    return data


def local_path(value, root=ROOT):
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def pretrained_path(model, root, suffixes, expected_task):
    """Locate a matching local or Hub-cached pretrained checkpoint without downloading."""
    if (model.get("task") != expected_task or model.get("training_status") != "pretrained"
            or not model.get("classes")):
        return None
    provenance = model.get("provenance") or {}
    if not provenance.get("source") or not provenance.get("revision"):
        return None
    candidates = [local_path(model.get("weights"), root)]
    if provenance.get("hub_repo") and provenance.get("hub_filename"):
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(provenance["hub_repo"], provenance["hub_filename"],
                                            revision=provenance["revision"])
            if isinstance(cached, str):
                candidates.append(Path(cached))
        except (ImportError, OSError, ValueError):
            pass
    for path in candidates:
        try:
            if (path and path.suffix.lower() in suffixes and path.is_file()
                    and file_digest(path) == provenance.get("weights_sha256")):
                return path
        except OSError:
            continue
    return None


def weights_path(model, root=ROOT):
    path = local_path(model.get("weights"), root)
    if model.get("format") in {"torchvision_fracture", "torchvision_mobilenet_v3"}:
        expected_task = "detect" if model["format"] == "torchvision_fracture" else "classify"
        return pretrained_path(model, root, {".pt", ".bin"}, expected_task)
    if model.get("format") == "rfdetr_onnx":
        return pretrained_path(model, root, {".onnx"}, "detect")
    if (model.get("training_status") != "trained" or not model.get("classes")
            or not path or path.suffix.lower() != ".pt" or not path.is_file()):
        return None
    manifest = local_path(model.get("training_file"), root)
    try:
        if not manifest or not manifest.is_file():
            return None
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if (record.get("status") != "trained" or record.get("task") != model.get("task")
                or record.get("classes") != model.get("classes")
                or record.get("weights_sha256") != file_digest(path)):
            return None
    except (OSError, ValueError, TypeError):
        return None
    return path


@lru_cache(maxsize=32)
def _digest(path, size, modified):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digest(path):
    path = Path(path)
    stat = path.stat()
    return _digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def evaluation_record(model, root=ROOT):
    """Return a matching evaluation and a human-readable reason if unavailable."""
    weights = weights_path(model, root)
    path = local_path(model.get("evaluation_file"), root)
    if not weights:
        return None, "The local checkpoint is missing or does not match its provenance."
    if not path:
        return None, "No local evaluation file is configured."
    if not path.is_file():
        return None, "The configured evaluation file is missing."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data["metrics"]
        if (data["weights_sha256"] != file_digest(weights)
                or data["task"] != model["task"]
                or data["classes"] != model["classes"]
                or data["split"] not in {"val", "test"}
                or not isinstance(metrics, dict) or not metrics
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in metrics.values())):
            return None, "The evaluation does not match the checkpoint, classes or task, or has invalid metrics."
        return data, None
    except (OSError, ValueError, KeyError, TypeError):
        return None, "The evaluation file could not be read or has an invalid format."


def evaluation(model, root=ROOT):
    """Accept only evaluation artifacts tied to the current weights and task."""
    return evaluation_record(model, root)[0]
