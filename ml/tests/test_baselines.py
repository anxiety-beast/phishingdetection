"""Baseline ML checks with synthetic numeric data, not the project dataset."""

import contextlib
import csv
import hashlib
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

from ml.src import train_baselines as training
from ml.src.prepare_groups import sha256_file
from ml.src.url_features import FEATURE_NAMES, schema_metadata


def create_fixture(root):
    """Create 80 learnable synthetic rows in 40 mixed-label domain groups."""
    rng = np.random.default_rng(42)
    rows = 80
    y = np.tile([0, 1], rows // 2).astype(np.int8)
    X = rng.uniform(0.05, 0.8, (rows, len(FEATURE_NAMES)))
    X[:, 0] = 1 + 5 * y + rng.uniform(0, 0.1, rows)
    groups = np.repeat(np.arange(rows // 2), 2)
    row_ids = [hashlib.sha256(f"synthetic-row-{i}".encode()).hexdigest() for i in range(rows)]
    directory = root / "data/processed/features/train"
    directory.mkdir(parents=True)
    schema = schema_metadata()
    (directory / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with (directory / "features.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "target", *FEATURE_NAMES])
        for i in range(rows):
            writer.writerow([row_ids[i], int(y[i]), *X[i]])
    with (directory / "groups.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "domain_group"])
        writer.writerows((row_ids[i], f"synthetic-group-{groups[i]}") for i in range(rows))
    split_dir = root / "data/processed/splits"
    split_dir.mkdir(parents=True)
    # Only the train file exists. Successful training must not request holdouts.
    (split_dir / "train.csv").write_text("synthetic split provenance fixture\n")
    split = {"partitions": {"train": {"rows": rows, "domain_groups": rows // 2,
        "target_counts": {"0": rows // 2, "1": rows // 2},
        "sha256": sha256_file(split_dir / "train.csv")}}}
    (split_dir / "split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
    manifest = {"partition": "train", "rows": rows, "domain_groups": rows // 2,
        "target_counts": {"0": rows // 2, "1": rows // 2},
        "signature": {"partition": "train", "schema_sha256": schema["schema_sha256"],
            "source_sha256": sha256_file(split_dir / "train.csv"),
            "split_manifest_sha256": sha256_file(split_dir / "split_manifest.json")},
        "output_sha256": {name: sha256_file(directory / name) for name in
                          ("features.csv", "groups.csv", "feature_schema.json")}}
    (directory / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return X, y, groups, directory


class BaselineTests(unittest.TestCase):
    def test_known_confusion_matrix_and_metrics(self):
        metrics = training.score_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.4, 0.9]))
        self.assertEqual(metrics["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        for name in ("precision", "recall", "f1", "accuracy", "false_positive_rate"):
            self.assertEqual(metrics[name], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)

    def test_scaler_fits_training_rows_only(self):
        X = np.array([[1.0, 1.0], [2.0, 3.0], [3.0, 1.0], [4.0, 3.0]])
        y = np.array([0, 1, 0, 1])
        model = training.fit_model(training.make_model("logistic_regression"), X, y)
        self.assertTrue(np.array_equal(model.named_steps["scaler"].mean_, X.mean(axis=0)))
        before = model.named_steps["scaler"].mean_.copy()
        training.positive_scores(model, np.array([[10000.0, 10000.0]]))
        self.assertTrue(np.array_equal(model.named_steps["scaler"].mean_, before))

    def test_grouped_cv_coverage_and_repeatability(self):
        groups = np.repeat(np.arange(40), 2)
        y = np.tile([0, 1], 40)
        X = np.ones((len(y), 3))
        first, details = training.grouped_folds(X, y, groups)
        again, _ = training.grouped_folds(X, y, groups)
        coverage = np.zeros(len(y))
        for (a, b), (c, d) in zip(first, again):
            self.assertTrue(np.array_equal(a, c) and np.array_equal(b, d))
            self.assertFalse(set(groups[a]) & set(groups[b]))
            coverage[b] += 1
        self.assertTrue(np.all(coverage == 1))
        self.assertTrue(all(fold["domain_overlap"] == 0 for fold in details))

    def test_loader_excludes_identifiers_and_preserves_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X, y, groups, _ = create_fixture(root)
            loaded_X, loaded_y, loaded_groups, _, _, _ = training.load_training(root)
            self.assertTrue(np.array_equal(X, loaded_X))
            self.assertTrue(np.array_equal(y, loaded_y))
            self.assertTrue(np.array_equal(groups, loaded_groups))
            self.assertEqual(loaded_X.shape[1], len(FEATURE_NAMES))

    def test_feature_tamper_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, folder = create_fixture(root)
            with (folder / "features.csv").open("a") as file:
                file.write("changed\n")
            with self.assertRaises(ValueError):
                training.load_training(root)

    def test_misaligned_groups_rejected_even_with_updated_file_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, folder = create_fixture(root)
            path = folder / "groups.csv"
            lines = path.read_text().splitlines()
            lines[1], lines[2] = lines[2], lines[1]
            path.write_text("\n".join(lines) + "\n")
            manifest_path = folder / "feature_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["output_sha256"]["groups.csv"] = sha256_file(path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                training.load_training(root)

    def test_training_only_end_to_end_and_saved_run_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X, _, _, _ = create_fixture(root)
            with patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS used")), \
                    patch.object(socket.socket, "connect", side_effect=AssertionError("Network used")), \
                    patch.object(requests.sessions.Session, "request", side_effect=AssertionError("HTTP used")):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = training.train_baselines(root)
            self.assertTrue(all(report["checks_passed"].values()))
            dummy = report["models"]["dummy"]["cv_summary"]["average_precision"]["mean"]
            logistic = report["models"]["logistic_regression"]["cv_summary"]["average_precision"]["mean"]
            self.assertGreater(logistic, dummy)
            destination = root / "models/baselines_v1"
            # Load only this test's own freshly written, trusted artifact.
            model = joblib.load(destination / "logistic_regression.joblib")
            self.assertEqual(model.n_features_in_, len(FEATURE_NAMES))
            scores = training.positive_scores(model, X)
            self.assertTrue(np.isfinite(scores).all())
            saved = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in destination.iterdir()}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(training.train_baselines(root), report)
            self.assertEqual(saved, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in destination.iterdir()})
            artifact = destination / "logistic_regression.joblib"
            artifact.write_bytes(b"modified")
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    training.train_baselines(root)
            self.assertEqual(artifact.read_bytes(), b"modified")


if __name__ == "__main__":
    unittest.main()
