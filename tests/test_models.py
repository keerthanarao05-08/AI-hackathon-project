import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from PIL import Image

from medvision.adapters import ClassificationAdapter, DetectionAdapter, ModelUnavailable, draw_detections
from medvision.registry import evaluation, evaluation_record, file_digest, load_registry, weights_path
from medvision.routing import routing_available, suggest_specialty


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "weights.pt").write_bytes(b"synthetic test fixture")
        self.model = {
            "id": "test", "specialty": "orthopedics", "task": "classify",
            "classes": ["orthopedics"], "weights": "weights.pt",
            "training_status": "trained", "training_file": "training.json",
            "validation_status": "validated", "evaluation_file": "eval.json",
            "specialty_map": {"orthopedics": "orthopedics"},
        }
        digest = file_digest(self.root / "weights.pt")
        (self.root / "training.json").write_text(json.dumps({
            "status": "trained", "task": "classify", "classes": self.model["classes"],
            "weights_sha256": digest,
        }))
        (self.root / "eval.json").write_text(json.dumps({
            "task": "classify", "classes": self.model["classes"],
            "weights_sha256": digest, "split": "test", "metrics": {"top1": 0.5},
        }))

    def test_registry_models_remain_unvalidated(self):
        for model in load_registry()["models"]:
            self.assertEqual(model["validation_status"], "unvalidated")
            self.assertIsNone(evaluation(model))

    def test_provenance_and_evaluation(self):
        self.assertIsNotNone(weights_path(self.model, self.root))
        self.assertEqual(evaluation(self.model, self.root)["metrics"]["top1"], 0.5)
        self.model["classes"] = ["other"]
        self.assertIsNone(weights_path(self.model, self.root))
        self.assertIsNone(evaluation(self.model, self.root))

    def test_evaluation_explains_missing_and_mismatched_files(self):
        self.model["evaluation_file"] = None
        record, reason = evaluation_record(self.model, self.root)
        self.assertIsNone(record)
        self.assertIn("No local evaluation", reason)
        self.model["evaluation_file"] = "missing.json"
        self.assertIn("missing", evaluation_record(self.model, self.root)[1])
        self.model["evaluation_file"] = "eval.json"
        data = json.loads((self.root / "eval.json").read_text())
        data["weights_sha256"] = "different"
        (self.root / "eval.json").write_text(json.dumps(data))
        self.assertIn("does not match", evaluation_record(self.model, self.root)[1])

    def test_router_requires_validation(self):
        self.assertTrue(routing_available(self.model, self.root))
        self.model["validation_status"] = "unvalidated"
        self.assertFalse(routing_available(self.model, self.root))
        with self.assertRaises(ModelUnavailable):
            suggest_specialty(self.model, Image.new("RGB", (20, 20)), self.root)

    def test_unconfigured_adapters_do_not_load(self):
        for adapter in (DetectionAdapter, ClassificationAdapter):
            with self.assertRaises(ModelUnavailable):
                adapter({"task": adapter.task}, self.root).analyze(Image.new("RGB", (10, 10)))

    def test_box_overlay_does_not_change_original(self):
        original = Image.new("RGB", (40, 40), "white")
        output = draw_detections(original, [{"label": "test", "score": 0.5, "box": [2, 2, 20, 20]}])
        self.assertEqual(original.getpixel((2, 2)), (255, 255, 255))
        self.assertNotEqual(output.getpixel((2, 2)), (255, 255, 255))

    def test_classification_is_one_image_class(self):
        adapter = ClassificationAdapter(self.model, self.root)
        result = SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=0.75))
        with patch.object(adapter, "_predict", return_value=result):
            output = adapter.analyze(Image.new("RGB", (10, 10)))
        self.assertEqual(output, {"task": "classify", "findings": [
            {"label": "orthopedics", "score": 0.75}
        ]})


if __name__ == "__main__":
    unittest.main()
