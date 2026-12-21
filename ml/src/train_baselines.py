"""Training-only grouped CV for dummy and logistic-regression baselines.

Run from project root: python ml/src/train_baselines.py
Requires ml/requirements-baseline.txt. No holdout data or network calls are used.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import warnings
from collections import Counter
from importlib import metadata
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml.src.prepare_groups import sha256_file
from ml.src.url_features import FEATURE_NAMES, schema_metadata

REQUIRED = {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.7.2",
            "joblib": "1.5.2", "threadpoolctl": "3.6.0", "tldextract": "5.3.0", "idna": "3.11"}
SEED, FOLDS, THREADS, DIAGNOSTIC_THRESHOLD = 42, 5, 4, 0.5
POLICY = "training-only-baselines-v1"
MODEL_CONFIG = {
    "dummy": {"strategy": "prior"},
    "logistic_regression": {"scaler": "StandardScaler fitted within each training fold",
        "C": 1.0, "solver": "lbfgs", "penalty": "l2", "max_iter": 3000, "tol": 0.0001},
}
METRICS = ("average_precision", "roc_auc", "accuracy", "precision", "recall",
           "f1", "false_positive_rate", "brier_score")


def load_training(root):
    """Verify provenance; load only ordered numeric inputs, labels and CV groups."""
    directory = root / "data/processed/features/train"
    feature_manifest_path = directory / "feature_manifest.json"
    manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "train" or manifest.get("signature", {}).get("partition") != "train":
        raise ValueError("Baseline training accepts the training partition only.")
    for name in ("features.csv", "groups.csv", "feature_schema.json"):
        if sha256_file(directory / name) != manifest.get("output_sha256", {}).get(name):
            raise ValueError("A training feature file differs from its manifest.")
    schema = json.loads((directory / "feature_schema.json").read_text(encoding="utf-8"))
    current_schema = schema_metadata()
    if schema != current_schema or schema["schema_sha256"] != manifest["signature"].get("schema_sha256"):
        raise ValueError("Feature schema, parser or source code changed after feature generation.")
    split_path = root / "data/processed/splits/split_manifest.json"
    if sha256_file(split_path) != manifest["signature"].get("split_manifest_sha256"):
        raise ValueError("Saved split manifest differs from feature provenance.")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    expected = split.get("partitions", {}).get("train", {})
    source_hash = sha256_file(root / "data/processed/splits/train.csv")
    if source_hash != expected.get("sha256") or source_hash != manifest["signature"].get("source_sha256"):
        raise ValueError("Training split changed after feature generation.")
    rows = manifest.get("rows")
    if not isinstance(rows, int) or rows <= 0 or rows != expected.get("rows"):
        raise ValueError("Training row count mismatch.")
    X = np.empty((rows, len(FEATURE_NAMES)), dtype=np.float64)
    y, groups = np.empty(rows, dtype=np.int8), np.empty(rows, dtype=np.int32)
    row_ids, seen, group_codes, counts = [], set(), {}, Counter()
    with (directory / "features.csv").open(encoding="utf-8", newline="") as file, \
            (directory / "groups.csv").open(encoding="utf-8", newline="") as group_file:
        reader, group_reader = csv.reader(file), csv.reader(group_file)
        if next(reader, None) != ["row_id", "target", *FEATURE_NAMES]:
            raise ValueError("Numeric feature columns/order do not match the schema.")
        if next(group_reader, None) != ["row_id", "domain_group"]:
            raise ValueError("Unexpected group-file columns.")
        number = 0
        for number, (row, group_row) in enumerate(zip_longest(reader, group_reader), start=1):
            if (number > rows or row is None or group_row is None
                    or len(row) != len(FEATURE_NAMES) + 2 or len(group_row) != 2):
                raise ValueError("Feature/group row counts or columns disagree.")
            row_id, target = row[:2]
            if (not re.fullmatch(r"[0-9a-f]{64}", row_id) or row_id in seen
                    or group_row[0] != row_id or not group_row[1] or target not in {"0", "1"}):
                raise ValueError(f"Invalid or misaligned training record at row {number}.")
            try:
                values = np.asarray(row[2:], dtype=np.float64)
            except ValueError:
                raise ValueError(f"Nonnumeric feature at training row {number}.") from None
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid numeric feature at training row {number}.")
            X[number - 1], y[number - 1] = values, int(target)
            groups[number - 1] = group_codes.setdefault(group_row[1], len(group_codes))
            row_ids.append(row_id)
            seen.add(row_id)
            counts[target] += 1
    actual_counts = {"0": counts["0"], "1": counts["1"]}
    if (number != rows or actual_counts != manifest.get("target_counts")
            or actual_counts != expected.get("target_counts")
            or not all(actual_counts.values())
            or len(group_codes) != manifest.get("domain_groups")
            or len(group_codes) != expected.get("domain_groups")):
        raise ValueError("Training class, row or group counts do not match provenance.")
    fingerprint = {"feature_manifest_sha256": sha256_file(feature_manifest_path),
        "split_manifest_sha256": sha256_file(split_path), "train_split_sha256": source_hash,
        "schema_sha256": schema["schema_sha256"],
        "feature_files": manifest["output_sha256"]}
    return X, y, groups, row_ids, schema, fingerprint


def grouped_folds(X, y, groups):
    if np.unique(groups).size < FOLDS:
        raise ValueError("At least five domain groups are required.")
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X, y, groups))
    coverage = np.zeros(len(y), dtype=np.int8)
    details = []
    for number, (training, validation) in enumerate(folds, start=1):
        train_groups, valid_groups = np.unique(groups[training]), np.unique(groups[validation])
        if np.intersect1d(train_groups, valid_groups).size:
            raise ValueError("Domain overlap inside a CV fold.")
        if len(np.unique(y[training])) != 2 or len(np.unique(y[validation])) != 2:
            raise ValueError("A CV fold lacks a target class; inspect group distribution.")
        coverage[validation] += 1
        details.append({"fold": number, "training_rows": len(training),
            "validation_rows": len(validation), "training_groups": len(train_groups),
            "validation_groups": len(valid_groups), "domain_overlap": 0,
            "validation_target_counts": {"0": int((y[validation] == 0).sum()),
                                         "1": int((y[validation] == 1).sum())}})
    if not np.all(coverage == 1):
        raise ValueError("CV must validate each training row exactly once.")
    return folds, details


def make_model(name):
    if name == "dummy":
        return DummyClassifier(strategy="prior", random_state=SEED)
    if name == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(
            C=1.0, solver="lbfgs", penalty="l2", max_iter=3000, tol=0.0001, random_state=SEED))])
    raise ValueError("Unknown model name.")


def fit_model(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(X, y)
        except ConvergenceWarning:
            raise ValueError("Logistic regression did not converge. Send this error before changing settings.") from None
    return model


def positive_scores(model, X):
    column = list(model.classes_).index(1)
    scores = model.predict_proba(X)[:, column]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid model scores.")
    return scores


def score_metrics(y, scores):
    prediction = (scores >= DIAGNOSTIC_THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)), "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)),
        "brier_score": float(brier_score_loss(y, scores)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def print_summary(report):
    summary = {"training_rows": report["training_rows"], "domain_groups": report["domain_groups"],
        "feature_count": report["feature_count"], "cv_folds": FOLDS,
        "diagnostic_threshold": DIAGNOSTIC_THRESHOLD,
        "models": {name: result["cv_summary"] for name, result in report["models"].items()},
        "checks_passed": report["checks_passed"], "release_ready": False,
        "evaluation_scope": report["evaluation_scope"]}
    print(json.dumps(summary, indent=2, allow_nan=False))


def train_baselines(root):
    root = Path(root).resolve()
    versions = {name: metadata.version(name) for name in REQUIRED}
    if versions != REQUIRED:
        raise ValueError("Install ml/requirements-baseline.txt before training.")
    print("Verifying training features and provenance...", flush=True)
    X, y, groups, row_ids, schema, inputs = load_training(root)
    signature = {"policy": POLICY, "seed": SEED, "cv_folds": FOLDS,
        "cv_splitter": "StratifiedGroupKFold(shuffle=True)", "thread_limit": THREADS,
        "diagnostic_threshold": DIAGNOSTIC_THRESHOLD, "models": MODEL_CONFIG,
        "dependencies": versions, "python_version": platform.python_version(),
        "inputs": inputs, "script_sha256": sha256_file(Path(__file__))}
    parent, destination = root / "models", root / "models/baselines_v1"
    if destination.exists():
        saved = json.loads((destination / "run_manifest.json").read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise ValueError("Existing run uses different inputs or settings; no files were overwritten.")
        for name, digest in saved.get("output_sha256", {}).items():
            if sha256_file(destination / name) != digest:
                raise ValueError("A saved baseline artifact changed; no files were overwritten.")
        print("Existing baseline run verified and reused.")
        report = json.loads((destination / "cv_report.json").read_text(encoding="utf-8"))
        print_summary(report)
        return report
    print("Creating five domain-disjoint training folds...", flush=True)
    folds, fold_details = grouped_folds(X, y, groups)
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".baseline-build-", dir=parent))
    started = time.perf_counter()
    try:
        oof = {name: np.full(len(y), np.nan) for name in MODEL_CONFIG}
        results = {name: {"fold_metrics": []} for name in MODEL_CONFIG}
        fold_ids = np.zeros(len(y), dtype=np.int8)
        with threadpool_limits(limits=THREADS):
            for number, (training, validation) in enumerate(folds, start=1):
                fold_ids[validation] = number
                for name in MODEL_CONFIG:
                    model = make_model(name)
                    fit_started = time.perf_counter()
                    fit_model(model, X[training], y[training])
                    fit_seconds = time.perf_counter() - fit_started
                    scores = positive_scores(model, X[validation])
                    oof[name][validation] = scores
                    metrics = score_metrics(y[validation], scores)
                    results[name]["fold_metrics"].append({"fold": number,
                        "fit_seconds": fit_seconds, **metrics})
                    print(f"Fold {number}/{FOLDS} | {name} | AP={metrics['average_precision']:.4f} "
                          f"ROC-AUC={metrics['roc_auc']:.4f}", flush=True)
            for name in MODEL_CONFIG:
                if not np.isfinite(oof[name]).all():
                    raise ValueError("Missing out-of-fold predictions.")
                results[name]["cv_summary"] = {metric: {
                    "mean": float(np.mean([row[metric] for row in results[name]["fold_metrics"]])),
                    "std": float(np.std([row[metric] for row in results[name]["fold_metrics"]], ddof=1))}
                    for metric in METRICS}
                results[name]["pooled_oof_metrics"] = score_metrics(y, oof[name])
                print(f"Fitting {name} on all training rows...", flush=True)
                model = fit_model(make_model(name), X, y)
                joblib.dump(model, stage / f"{name}.joblib", compress=3)

        with (stage / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["row_id", "target", "fold", "dummy_score", "logistic_score"])
            for index, row_id in enumerate(row_ids):
                writer.writerow([row_id, int(y[index]), int(fold_ids[index]),
                                 float(oof["dummy"][index]), float(oof["logistic_regression"][index])])
        membership = hashlib.sha256()
        for row_id, fold_id in zip(row_ids, fold_ids):
            membership.update(f"{row_id},{int(fold_id)}\n".encode("ascii"))
        report = {"policy": POLICY, "training_rows": len(y), "feature_count": X.shape[1],
            "domain_groups": int(np.unique(groups).size), "seed": SEED, "cv_folds": FOLDS,
            "diagnostic_threshold": DIAGNOSTIC_THRESHOLD,
            "threshold_policy": "0.5 is a fixed CV diagnostic, not a deployment threshold",
            "evaluation_scope": "Grouped CV within train only; no calibration, policy or locked-test rows loaded",
            "models": results, "folds": fold_details,
            "fold_membership_sha256": membership.hexdigest(),
            "selection_note": "Compare mean fold average precision; no release model has been selected",
            "checks_passed": {"training_provenance_verified": True, "domain_disjoint_cv": True,
                "every_training_row_validated_once": True, "both_classes_in_every_fold": True,
                "scaling_inside_training_folds": True, "finite_oof_scores": True},
            "feature_names": list(FEATURE_NAMES), "schema_sha256": schema["schema_sha256"],
            "elapsed_seconds": time.perf_counter() - started,
            "hardware": {"os": platform.system(), "machine": platform.machine(),
                         "logical_cpu_count": os.cpu_count(), "math_thread_limit": THREADS},
            "release_ready": False,
            "remaining": ["Random forest and XGBoost comparisons on training-side CV",
                "Calibration method selection using training-side evidence",
                "Fit calibration on calibration partition", "Thresholds on policy partition",
                "Final frozen-candidate evaluation on locked test"],
        }
        (stage / "cv_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        installed = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in metadata.distributions()
                           if dist.metadata.get("Name"))
        (stage / "environment-lock.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")
        artifacts = {file.name: sha256_file(file) for file in stage.iterdir() if file.is_file()}
        run_manifest = {"signature": signature, "output_sha256": artifacts,
            "artifact_status": "Uncalibrated baseline candidates; not approved for API deployment",
            "target_meaning": {"0": "legitimate", "1": "phishing"}}
        (stage / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise ValueError("Baseline directory appeared during training; no existing files were overwritten.")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print_summary(report)
    print("Saved: models/baselines_v1/")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        train_baselines(args.project_root)
    except (ValueError, OSError, csv.Error, metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"Baseline training failed: {exc}\n")
