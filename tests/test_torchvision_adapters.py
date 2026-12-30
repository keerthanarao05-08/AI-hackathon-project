"""Synthetic tests for the independent torchvision research adapters."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from medvision.adapters import ModelUnavailable, analyze
from medvision.registry import ROOT, load_registry, weights_path
from medvision.torchvision_adapters import BONE_CLASSES, RETINA_CLASSES


class TorchvisionAdapterTests(unittest.TestCase):
    def test_missing_and_changed_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for fmt, task, classes in (
                ("torchvision_fracture", "detect", BONE_CLASSES),
                ("torchvision_mobilenet_v3", "classify", RETINA_CLASSES),
            ):
                config = {"format": fmt, "task": task, "classes": list(classes),
                          "weights": "fixture.pt", "training_status": "pretrained",
                          "provenance": {"source": "fixture", "revision": "fixture",
                                         "weights_sha256": hashlib.sha256(b"original").hexdigest()}}
                self.assertIsNone(weights_path(config, root))
                (root / "fixture.pt").write_bytes(b"changed")
                self.assertIsNone(weights_path(config, root))
                with self.assertRaises(ModelUnavailable):
                    analyze(config, Image.new("RGB", (16, 16)), root)
                (root / "fixture.pt").unlink()

    def test_class_mapping_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fixture.pt").write_bytes(b"fixture")
            config = {"format": "torchvision_mobilenet_v3", "task": "classify",
                      "classes": ["wrong"], "weights": "fixture.pt", "training_status": "pretrained",
                      "provenance": {"source": "fixture", "revision": "fixture",
                                     "weights_sha256": hashlib.sha256(b"fixture").hexdigest()}}
            with patch("medvision.torchvision_adapters._load_model") as load:
                with self.assertRaises(ModelUnavailable):
                    analyze(config, Image.new("RGB", (16, 16)), root)
                load.assert_not_called()

    def check_local_model(self, model_id):
        model = next(m for m in load_registry()["models"] if m["id"] == model_id)
        if not weights_path(model, ROOT):
            self.skipTest("Local checkpoint unavailable or checksum mismatch")
        result = analyze(model, Image.new("RGB", (96, 80), "white"))
        self.assertEqual(result["task"], model["task"])
        for finding in result["findings"]:
            self.assertIn(finding["label"], model["classes"])
            self.assertTrue(0 <= finding["score"] <= 1)
        if model["task"] == "classify":
            self.assertEqual(len(result["findings"]), 1)

    def test_bone_checkpoint_on_synthetic_image(self):
        self.check_local_model("bone_detector")

    def test_retina_checkpoint_on_synthetic_image(self):
        self.check_local_model("retina_classifier")


if __name__ == "__main__":
    unittest.main()
