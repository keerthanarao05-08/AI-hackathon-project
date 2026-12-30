"""Synthetic decoding tests and an optional local-checkpoint smoke test."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from medvision.adapters import ModelUnavailable, analyze
from medvision.onnx_detector import CLASSES, decode_outputs, preprocess
from medvision.registry import ROOT, load_registry, weights_path


class ONNXDetectorTests(unittest.TestCase):
    def test_preprocessing(self):
        x = preprocess(Image.new("RGB", (40, 20), (255, 0, 0)))
        self.assertEqual(x.shape, (1, 3, 576, 576))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[0, :, 0, 0],
                                   (np.array([1, 0, 0]) - [0.485, 0.456, 0.406])
                                   / [0.229, 0.224, 0.225], rtol=1e-6)

    def test_decode_sigmoid_extra_logit_and_coordinates(self):
        boxes = np.array([[[0.5, 0.5, 0.4, 0.2], [0.5, 0.5, 0.1, 0.1]]])
        logits = np.full((1, 2, 9), -10.0)
        logits[0, 0, 2] = 0.0
        logits[0, :, 8] = 20.0  # Extra logit must never become a class.
        findings = decode_outputs(boxes, logits, (100, 200))
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["label"], "Effusion")
        self.assertAlmostEqual(findings[0]["score"], 0.5)
        np.testing.assert_allclose(findings[0]["box"], [30, 80, 70, 120])

    def test_invalid_outputs_rejected(self):
        with self.assertRaises(ValueError):
            decode_outputs(np.zeros((1, 2, 4)), np.zeros((1, 2, 8)), (10, 10))

    def test_missing_or_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {"format": "rfdetr_onnx", "task": "detect", "training_status": "pretrained",
                      "weights": "model.onnx", "classes": list(CLASSES),
                      "provenance": {"source": "test fixture", "revision": "fixture",
                                     "weights_sha256": hashlib.sha256(b"original").hexdigest()}}
            self.assertIsNone(weights_path(config, root))
            (root / "model.onnx").write_bytes(b"changed")
            self.assertIsNone(weights_path(config, root))
            with self.assertRaises(ModelUnavailable):
                analyze(config, Image.new("RGB", (10, 10)), root)

    def test_adapter_dispatch_with_mock_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.onnx").write_bytes(b"fixture")
            config = {"format": "rfdetr_onnx", "task": "detect", "training_status": "pretrained",
                      "weights": "model.onnx", "classes": list(CLASSES),
                      "provenance": {"source": "test fixture", "revision": "fixture",
                                     "weights_sha256": hashlib.sha256(b"fixture").hexdigest()}}
            with patch("medvision.onnx_detector._session") as session:
                session.return_value.run.return_value = (
                    np.array([[[0.5, 0.5, 0.2, 0.2]]]), np.full((1, 1, 9), -10.0))
                result = analyze(config, Image.new("RGB", (40, 20)), root)
                self.assertEqual(result, {"task": "detect", "findings": []})
                self.assertEqual(session.return_value.run.call_args.args[0], ["dets", "labels"])

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") and
                         (ROOT / "local_models/chest/rfdetr_nih.onnx").is_file(),
                         "Local checkpoint or ONNX Runtime unavailable")
    def test_real_checkpoint_synthetic_image(self):
        config = next(m for m in load_registry()["models"] if m["id"] == "chest_detector")
        result = analyze(config, Image.new("RGB", (64, 80), "white"))
        self.assertEqual(result["task"], "detect")
        for finding in result["findings"]:
            self.assertIn(finding["label"], CLASSES)
            self.assertTrue(0 <= finding["score"] <= 1)
            self.assertEqual(len(finding["box"]), 4)


if __name__ == "__main__":
    unittest.main()
