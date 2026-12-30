import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medvision.model_downloads import CheckpointUnavailable, download_checkpoint
from medvision.registry import weights_path


class CloudCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cached = self.root / "cached.pt"
        self.cached.write_bytes(b"synthetic checkpoint fixture")
        self.model = {
            "format": "torchvision_fracture", "task": "detect", "training_status": "pretrained",
            "classes": ["Fracture"], "weights": "local_models/bone/missing.pt",
            "provenance": {"source": "fixture", "hub_repo": "example/model",
                           "hub_filename": "cached.pt", "revision": "fixture-revision",
                           "weights_sha256": hashlib.sha256(self.cached.read_bytes()).hexdigest()},
        }

    def test_cached_checkpoint_works_without_download(self):
        with patch("huggingface_hub.try_to_load_from_cache", return_value=str(self.cached)), \
                patch("huggingface_hub.hf_hub_download") as download:
            self.assertEqual(weights_path(self.model, self.root), self.cached)
            self.assertEqual(download_checkpoint(self.model, self.root), self.cached)
            download.assert_not_called()

    def test_first_download_then_reuse(self):
        with patch("huggingface_hub.try_to_load_from_cache", side_effect=[None, str(self.cached), str(self.cached)]), \
                patch("huggingface_hub.hf_hub_download", return_value=str(self.cached)) as download:
            self.assertEqual(download_checkpoint(self.model, self.root), self.cached)
            self.assertEqual(download_checkpoint(self.model, self.root), self.cached)
            download.assert_called_once_with(repo_id="example/model", filename="cached.pt",
                                             revision="fixture-revision", token=False)

    def test_failed_or_mismatched_download_is_not_used(self):
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                patch("huggingface_hub.hf_hub_download", side_effect=OSError("fixture failure")):
            with self.assertRaises(CheckpointUnavailable):
                download_checkpoint(self.model, self.root)
        self.model["provenance"]["weights_sha256"] = "0" * 64
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                patch("huggingface_hub.hf_hub_download", return_value=str(self.cached)):
            with self.assertRaises(CheckpointUnavailable):
                download_checkpoint(self.model, self.root)


if __name__ == "__main__":
    unittest.main()
