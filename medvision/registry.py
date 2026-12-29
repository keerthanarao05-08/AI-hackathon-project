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


def weights_path(model, root=ROOT):
    path = local_path(model.get("weights"), root)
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


def evaluation(model, root=ROOT):
    """Accept only evaluation artifacts tied to the current weights and task."""
    weights = weights_path(model, root)
    path = local_path(model.get("evaluation_file"), root)
    if not weights or not path or not path.is_file():
        return None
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
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None
