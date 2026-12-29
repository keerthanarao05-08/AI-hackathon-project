import csv
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from medvision.training import check_patient_splits, dataset_splits, detection_metrics


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for split in ("train", "val", "test"):
            folder = self.root / split / "class_a"
            folder.mkdir(parents=True)
            (folder / "image.png").write_bytes(b"synthetic fixture")
        self.splits = dataset_splits("classify", self.root)
        self.manifest = self.root / "patients.csv"

    def write_manifest(self, patient_ids):
        with self.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["patient_id", "image_path", "split"])
            for patient, split in zip(patient_ids, ("train", "val", "test")):
                writer.writerow([patient, f"{split}/class_a/image.png", split])

    def test_patient_separation(self):
        self.write_manifest(["a", "b", "c"])
        check_patient_splits(self.manifest, self.splits)
        self.write_manifest(["a", "a", "c"])
        with self.assertRaises(ValueError):
            check_patient_splits(self.manifest, self.splits)

    def test_manifest_must_cover_all_images(self):
        self.write_manifest(["a", "b"])
        with self.assertRaises(ValueError):
            check_patient_splits(self.manifest, self.splits)

    def test_detection_metrics_are_read_from_evaluation(self):
        box = SimpleNamespace(mp=0.2, mr=0.3, map50=0.4, map=0.1)
        self.assertEqual(detection_metrics(SimpleNamespace(box=box))["mAP50"], 0.4)


if __name__ == "__main__":
    unittest.main()
