import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml.src.reliability import analyze


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.csv = "row_id,target,fold,m\na,0,1,0\nb,1,1,1\nc,0,2,0.5\nd,1,2,0.2\n"
        self.save(self.csv)

    def save(self, data):
        report = dict(experiment="cybershield-grouped-training-comparison-v1",
                      training_rows=4, diagnostic_threshold=0.5, cv_folds=2,
                      models={"m": {}}, coverage={"legitimate": {"other": 0}})
        hashes = {}
        for name, text in [("comparison.json", json.dumps(report)), ("oof_predictions.csv", data)]:
            (self.folder / name).write_bytes(text.encode())
            hashes[name] = hashlib.sha256(text.encode()).hexdigest()
        (self.folder / "run_manifest.json").write_text(json.dumps({"output_sha256": hashes}))

    def test_metrics_and_endpoints(self):
        model = analyze(self.folder)["models"]["m"]
        self.assertAlmostEqual(model["ece"], 0.325)
        self.assertEqual(model["highest_fpr"], 1)
        self.assertEqual(model["lowest_recall"], 0)
        self.assertEqual(model["bins"][-1]["mean_score"], 1)
        self.assertEqual(model["folds"]["1"]["tp"], 1)

    def test_checksum(self):
        (self.folder / "oof_predictions.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            analyze(self.folder)

    def test_invalid_rows(self):
        for replacement in ["a,1,2,0", "d,1,2,nan", "d,1,2,1.2", "d,1,3,0", "d,0,2,0"]:
            with self.subTest(row=replacement):
                self.save(self.csv.replace("d,1,2,0.2", replacement))
                with self.assertRaises(ValueError):
                    analyze(self.folder)
