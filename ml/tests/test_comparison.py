"""Run with python -m unittest discover -s ml/tests -p test_comparison.py -v"""
import contextlib
import csv
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import requests
import xgboost as xgb

from ml.src import compare_models as compare
from ml.src import homepage_check as audit
from ml.src import train_baselines
from ml.src.build_features import build_features
from ml.src.prepare_groups import canonical_key, sha256_file
from ml.src.url_features import schema_metadata


def sample_project(root):
    """Inert test addresses, paired by IP. Other partitions are absent."""
    folder = root / "data/processed/splits"
    folder.mkdir(parents=True)
    file = folder / "train.csv"
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["URL", "canonical_url", "target", "domain_group"])
        for n in range(1, 31):
            host = f"192.0.2.{n}"
            for label, path in enumerate(["", f"/sample/{n}"]):
                url = "https://" + host + path
                writer.writerow([url, canonical_key(url)[0], label, "ip:" + host])
    schema = schema_metadata()
    data = {"split_policy": "grouped-balanced-greedy-v1",
            "canonical_policy_version": schema["canonical_policy_version"],
            "grouping_dependencies": schema["dependencies"],
            "psl_snapshot_sha256": schema["psl_snapshot_sha256"],
            "partitions": {"train": {"rows": 60, "domain_groups": 30, "target_counts": {"0": 30, "1": 30},
                                     "sha256": sha256_file(file)}}}
    (folder / "split_manifest.json").write_text(json.dumps(data))
    build_features(root)
    train_baselines.train_baselines(root)


class ComparisonTests(unittest.TestCase):
    def test_root_mapping_and_preserved_components(self):
        self.assertEqual(audit.normalized_vector("https://example.com"),
                         audit.normalized_vector("https://example.com/"))
        for link in ("https://example.com/a", "https://example.com?x=1", "https://example.com#part"):
            self.assertEqual(audit.normalize_homepage(link), link)

    def test_paired_counts_and_direction(self):
        stats = audit.paired_summary([0.7, 0.2, 0.6, 0.1], [0.1, 0.8, 0.7, 0.5])
        self.assertEqual((stats["original_flags"], stats["with_slash_flags"]), (2, 3))
        self.assertEqual((stats["new_flags"], stats["cleared_flags"]), (2, 1))
        self.assertEqual(stats["changed_decisions"], 3)
        self.assertEqual(audit.paired_summary([], []), {"pairs": 0})

    def test_overlap_detected(self):
        groups = np.repeat(np.arange(5), 2)
        ids = groups + 1
        y = np.tile([0, 1], 5)
        compare.validate_folds(y, groups, ids)
        ids[0], ids[2] = ids[2], ids[0]
        with self.assertRaisesRegex(ValueError, "crosses"):
            compare.validate_folds(y, groups, ids)

    def test_fold_integrity_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            sample_project(root)
            path = root / "models/baselines_v1/oof_predictions.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                compare.run(root)
            self.assertFalse((root / "models/comparison_v1").exists())

    def test_pipeline_no_holdouts_or_network_and_verified_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(socket.socket, "connect", side_effect=AssertionError("Network")), \
                patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS")), \
                patch.object(requests.sessions.Session, "request", side_effect=AssertionError("HTTP")):
            root = Path(tmp)
            sample_project(root)
            report = compare.run(root)
            self.assertEqual(report["training_rows"], 60)
            self.assertTrue(all(report["checks_passed"].values()))
            for name in compare.NORMALIZED:
                self.assertEqual(report["homepage_check"][name]["pairs"], 30)
                self.assertEqual(report["homepage_check"][name]["changed_decisions"], 0)
            self.assertEqual(report["coverage"]["legitimate"]["other"], 0)
            self.assertEqual(set(report["models"]), set(compare.MODELS))
            output = root / "models/comparison_v1"
            for name in compare.ARTIFACTS:
                self.assertTrue((output / name).is_file())
            vector = np.asarray([audit.feature_vector("https://example.com/")])
            model = xgb.XGBClassifier()
            model.load_model(str(output / "xgboost.ubj"))
            forest = joblib.load(output / "random_forest.joblib")
            for item in [model, forest]:
                self.assertTrue(np.isfinite(item.predict_proba(vector)).all())
            old = (output / "summary.txt").stat().st_mtime_ns
            self.assertEqual(compare.run(root), report)
            self.assertEqual(old, (output / "summary.txt").stat().st_mtime_ns)
            (output / "summary.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                compare.run(root)
            self.assertEqual((output / "summary.txt").read_text(), "changed")
