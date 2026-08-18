import tempfile
import unittest
from pathlib import Path

from somnopy_actigraphy.dataset import generate_demo_dataset, save_csv
from somnopy_actigraphy.manifest import load_manifest


class ManifestTests(unittest.TestCase):
    def _write_fixture(self, folder: str) -> Path:
        root = Path(folder)
        rows = ["path,dataset_id,participant_id,recording_id,split,epoch_seconds"]
        for index, split in enumerate(("train", "train", "test"), start=1):
            path = save_csv(generate_demo_dataset(120, index), root / f"r{index}.csv")
            rows.append(f"{path.name},study-{index % 2},p{index},r{index},{split},30")
        manifest = root / "manifest.csv"
        manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return manifest

    def test_manifest_loads_multiple_datasets_lazily(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = load_manifest(self._write_fixture(folder))
            self.assertEqual(manifest.counts_by_dataset(), {"study-1": 2, "study-0": 1})
            self.assertEqual(len(manifest.select("train")), 2)
            loaded = manifest.load("test")
        self.assertEqual(loaded[0].participant_id, "p3")
        self.assertEqual(loaded[0].dataset_id, "study-1")

    def test_manifest_rejects_participant_split_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._write_fixture(folder)
            text = path.read_text(encoding="utf-8").replace("p3,r3,test", "p1,r3,test")
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "multiple manifest splits"):
                load_manifest(path)

    def test_manifest_reports_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            path.write_text("path,dataset_id\na.csv,study\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing manifest columns"):
                load_manifest(path)

    def test_manifest_strips_whitespace_around_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._write_fixture(folder)
            text = path.read_text(encoding="utf-8").replace("r1.csv,", " r1.csv ,")
            path.write_text(text, encoding="utf-8")
            manifest = load_manifest(path)
        self.assertEqual(manifest.entries[0].path.name, "r1.csv")

    def test_manifest_rejects_the_same_file_under_two_identities(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recording = save_csv(generate_demo_dataset(120, 1), root / "recording.csv")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "path,dataset_id,participant_id,recording_id,split,epoch_seconds\n"
                f"{recording.name},study,p1,r1,train,30\n"
                f"{recording.name},study,p2,r2,test,30\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "cannot occur more than once"):
                load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
