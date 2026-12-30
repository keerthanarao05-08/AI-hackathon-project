"""Shared helpers for explicit, local research training and evaluation."""
import argparse
import csv
import json
from pathlib import Path

from .registry import file_digest

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def names_list(names):
    return [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)


def local_weights(value):
    path = Path(value).resolve()
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise ValueError("Provide an existing local .pt checkpoint.")
    return path


def _images(directory):
    if not directory.is_dir():
        raise ValueError("A dataset split directory is missing.")
    return {p.resolve() for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}


def dataset_splits(task, data):
    """Enumerate local images so patient manifests can be checked for coverage."""
    path = Path(data).resolve()
    if task == "classify":
        splits = {s: _images(path / s) for s in ("train", "val", "test") if (path / s).is_dir()}
    else:
        import yaml
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        root = Path(config.get("path", path.parent))
        if not root.is_absolute():
            root = path.parent / root
        splits = {}
        for split in ("train", "val", "test"):
            value = config.get(split)
            if not value:
                continue
            if not isinstance(value, str):
                raise ValueError("Use local split directories in the detection YAML.")
            directory = Path(value)
            splits[split] = _images(directory if directory.is_absolute() else root / directory)
    if not splits.get("train") or not splits.get("val"):
        raise ValueError("Nonempty train and val splits are required.")
    all_images = set()
    for images in splits.values():
        if all_images.intersection(images):
            raise ValueError("An image appears in multiple splits.")
        all_images.update(images)
    return splits


def check_patient_splits(manifest, splits):
    """Require complete coverage and keep each pseudonymous patient in one split."""
    manifest = Path(manifest).resolve()
    patients, seen = {}, {}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"patient_id", "image_path", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs patient_id, image_path and split columns.")
        for row in reader:
            patient, split = row["patient_id"].strip(), row["split"].strip()
            image = Path(row["image_path"].strip())
            image = (image if image.is_absolute() else manifest.parent / image).resolve()
            if not patient or split not in splits or image not in splits[split] or image in seen:
                raise ValueError("Manifest contains an invalid or duplicate row.")
            if patient in patients and patients[patient] != split:
                raise ValueError("A patient appears in multiple splits.")
            patients[patient] = split
            seen[image] = split
    if len(seen) != sum(len(images) for images in splits.values()):
        raise ValueError("Manifest does not cover every dataset image.")


def check_data(task, data, patient_manifest, no_patient_ids):
    splits = dataset_splits(task, data)
    if patient_manifest:
        check_patient_splits(patient_manifest, splits)
    elif not no_patient_ids:
        raise ValueError("Provide --patient-manifest or explicitly acknowledge --no-patient-ids.")
    return splits


def check_class_mapping(task, data, names):
    """Prevent evaluating a checkpoint against a different label ordering."""
    path = Path(data).resolve()
    if task == "classify":
        for split in ("train", "val", "test"):
            directory = path / split
            if directory.is_dir():
                labels = sorted(p.name for p in directory.iterdir() if p.is_dir())
                if labels != names:
                    raise ValueError("Classification folder names must match checkpoint classes.")
    else:
        import yaml
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if names_list(config["names"]) != names:
            raise ValueError("Detection YAML classes must match checkpoint classes.")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def classification_metrics(metrics):
    result = {"top1_accuracy": float(metrics.top1), "top5_accuracy": float(metrics.top5)}
    matrix = getattr(getattr(metrics, "confusion_matrix", None), "matrix", None)
    if matrix is not None and len(matrix.shape) == 2 and matrix.shape[0] == matrix.shape[1]:
        import numpy as np
        matrix = np.asarray(matrix, dtype=float)
        diagonal = np.diag(matrix)
        precision = np.divide(diagonal, matrix.sum(axis=1), out=np.zeros_like(diagonal),
                              where=matrix.sum(axis=1) != 0)
        recall = np.divide(diagonal, matrix.sum(axis=0), out=np.zeros_like(diagonal),
                           where=matrix.sum(axis=0) != 0)
        result.update(macro_precision=float(precision.mean()), macro_recall=float(recall.mean()))
    return result


def detection_metrics(metrics):
    box = metrics.box
    return {"precision": float(box.mp), "recall": float(box.mr),
            "mAP50": float(box.map50), "mAP50_95": float(box.map)}


def run_training(task):
    parser = argparse.ArgumentParser(description=f"Fine-tune a local YOLO {task} checkpoint.")
    parser.add_argument("--weights", required=True, help="Existing local pretrained .pt checkpoint")
    parser.add_argument("--data", required=True, help="Local dataset YAML or classification root")
    parser.add_argument("--dataset-name", required=True, help="Non-sensitive dataset name")
    parser.add_argument("--patient-manifest")
    parser.add_argument("--no-patient-ids", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640 if task == "detect" else 224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="research_runs")
    parser.add_argument("--name", default=task)
    args = parser.parse_args()
    weights = local_weights(args.weights)
    check_data(task, args.data, args.patient_manifest, args.no_patient_ids)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != task:
        raise ValueError("Pretrained checkpoint task does not match the script.")
    model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz,
                device=args.device, workers=0, plots=False, project=args.project, name=args.name)
    best = Path(model.trainer.best).resolve()
    if not best.is_file():
        raise RuntimeError("Training did not produce a best checkpoint.")
    trained = YOLO(str(best))
    if trained.task != task:
        raise RuntimeError("Unexpected trained checkpoint task.")
    manifest = {"status": "trained", "task": task, "classes": names_list(trained.names),
                "dataset": args.dataset_name, "weights_sha256": file_digest(best)}
    write_json(best.parent / "training_manifest.json", manifest)
    print("Training completed. Checkpoint and training manifest:", best.parent)


def run_evaluation(task):
    parser = argparse.ArgumentParser(description=f"Evaluate a local YOLO {task} checkpoint.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--patient-manifest")
    parser.add_argument("--no-patient-ids", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640 if task == "detect" else 224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, help="Evaluation JSON output path")
    args = parser.parse_args()
    weights = local_weights(args.weights)
    splits = check_data(task, args.data, args.patient_manifest, args.no_patient_ids)
    if not splits.get(args.split):
        raise ValueError("Requested evaluation split is missing or empty.")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != task:
        raise ValueError("Checkpoint task does not match the script.")
    check_class_mapping(task, args.data, names_list(model.names))
    metrics = model.val(data=str(Path(args.data).resolve()), split=args.split, imgsz=args.imgsz,
                        device=args.device, workers=0, plots=False)
    values = detection_metrics(metrics) if task == "detect" else classification_metrics(metrics)
    record = {"origin": "local", "generated_by": "medvision.training.run_evaluation (YOLO)",
              "task": task, "classes": names_list(model.names), "dataset": args.dataset_name,
              "weights_sha256": file_digest(weights), "split": args.split, "metrics": values}
    write_json(args.output, record)
    print("Evaluation saved to", args.output)
