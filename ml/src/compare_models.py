"""Reproduce training folds, compare trees, and measure homepage sensitivity."""

import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
import xgboost as xgb

from ml.src import homepage_check as audit
from ml.src import train_baselines as base
from ml.src.prepare_groups import sha256_file


DIAG = base.DIAGNOSTIC_THRESHOLD
XGB_PACKAGE = "xgboost" if sys.platform == "win32" else "xgboost-cpu"
DEPENDENCIES = {**base.REQUIRED, XGB_PACKAGE: "3.0.4"}
RF = dict(n_estimators=120, min_samples_leaf=2, max_features="sqrt",
          max_depth=18, random_state=42, n_jobs=4)
XGB = dict(n_estimators=180, learning_rate=0.08, max_depth=5, min_child_weight=4,
           subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
           objective="binary:logistic", eval_metric="logloss", tree_method="hist",
           device="cpu", random_state=42, n_jobs=4)
NORMALIZED = ("normalized_logistic", "normalized_forest", "normalized_xgboost")
MODELS = ("dummy", "logistic_regression", "random_forest", "xgboost", *NORMALIZED)
ARTIFACTS = ("random_forest.joblib", "xgboost.ubj", "normalized_logistic.joblib",
             "normalized_forest.joblib", "normalized_xgboost.ubj", "comparison.json",
             "oof_predictions.csv", "summary.txt")


def make_model(name):
    if name in ("random_forest", "normalized_forest"):
        return RandomForestClassifier(**RF)
    if name in ("xgboost", "normalized_xgboost"):
        return xgb.XGBClassifier(**XGB)
    if name in ("logistic_regression", "normalized_logistic"):
        return base.make_model("logistic_regression")
    raise ValueError("Unknown comparison model.")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_predictions(folder, y, groups, ids, fingerprints):
    """Use the saved out-of-fold membership, including the original row order."""
    run = read_json(folder / "run_manifest.json")
    signature = run["signature"]
    if (signature["inputs"] != fingerprints or signature["policy"] != base.POLICY
            or signature["cv_folds"] != base.FOLDS or signature["diagnostic_threshold"] != DIAG
            or signature["dependencies"] != base.REQUIRED
            or signature["script_sha256"] != sha256_file(Path(base.__file__))):
        raise ValueError("Baseline experiment and current training inputs or code differ.")
    for filename in ("cv_report.json", "oof_predictions.csv"):
        if sha256_file(folder / filename) != run["output_sha256"].get(filename):
            raise ValueError("The saved baseline report or scores changed.")
    report = read_json(folder / "cv_report.json")
    digest = hashlib.sha256()
    scores = {name: np.empty(len(y)) for name in MODELS[:2]}
    fold_ids = np.zeros(len(y), dtype=np.int8)
    n = 0
    with (folder / "oof_predictions.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["row_id", "target", "fold", "dummy_score", "logistic_score"]:
            raise ValueError("Unexpected saved baseline columns.")
        for n, row in enumerate(reader, 1):
            i = n - 1
            if n > len(y) or len(row) != 5 or row[0] != ids[i] or row[1] != str(y[i]):
                raise ValueError("Baseline row order or targets differ from the training files.")
            fold = int(row[2])
            if not 1 <= fold <= base.FOLDS:
                raise ValueError("Invalid fold ID.")
            fold_ids[i] = fold
            digest.update(f"{row[0]},{fold}\n".encode("ascii"))
            scores["dummy"][i], scores["logistic_regression"][i] = map(float, row[3:])
    if n != len(y) or digest.hexdigest() != report["fold_membership_sha256"]:
        raise ValueError("Fold membership differs from the saved baseline.")
    for values in scores.values():
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Invalid baseline scores.")
    validate_folds(y, groups, fold_ids)
    return fold_ids, scores, report


def validate_folds(y, groups, fold_ids):
    if sorted(np.unique(fold_ids).tolist()) != list(range(1, base.FOLDS + 1)):
        raise ValueError("Missing or invalid fold.")
    for fold in range(1, base.FOLDS + 1):
        valid = fold_ids == fold
        if np.intersect1d(groups[valid], groups[~valid]).size:
            raise ValueError("Domain group crosses fold boundaries.")
        if min(np.unique(y[valid]).size, np.unique(y[~valid]).size) != 2:
            raise ValueError("Every fold needs both classes.")


def summarize(y, score, fold_ids):
    metrics = [base.score_metrics(y[fold_ids == k], score[fold_ids == k])
               for k in range(1, base.FOLDS + 1)]
    summary = {}
    for metric in base.METRICS:
        values = [record[metric] for record in metrics]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
    return {"cv_summary": summary, "fold_metrics": metrics,
            "pooled_oof_metrics": base.score_metrics(y, score)}


def describe(report):
    lines = ["CyberShield ML | Five grouped folds within training",
             f"Rows {report['training_rows']:,} | Groups {report['domain_groups']:,} | Diagnostic cutoff {DIAG}",
             "Mean scores across folds. Each row was scored by a model that excluded its domain group.",
             f"{'Model':<22} {'AP':>9} {'Recall':>10} {'FPR':>10} {'Brier':>10}"]
    for name in MODELS:
        metrics = report["models"][name]["cv_summary"]
        lines.append(f"{name:<22} {metrics['average_precision']['mean']:>9.6f} "
                     f"{metrics['recall']['mean']:>10.4%} {metrics['false_positive_rate']['mean']:>10.4%} "
                     f"{metrics['brier_score']['mean']:>10.6f}")
    lines += ["", "Training coverage"]
    for label, info in report["coverage"].items():
        lines.append(f"{label} | {info['homepage']:,} homepages | {info['other']:,} other links")
    lines += ["", "Legitimate homepage pairs | Flag counts before and after adding a trailing slash"]
    for name, entry in report["homepage_check"].items():
        if entry["pairs"]:
            lines.append(f"{name:<22} {entry['original_flags']:>6,} to {entry['with_slash_flags']:>6,} "
                         f"of {entry['pairs']:,} | {entry['changed_decisions']:,} changed decisions")
    if report["coverage"]["legitimate"]["other"] == 0:
        lines.append("Coverage gap. This training set cannot estimate false positives on legitimate deep links.")
    lines += ["The normalized models are exploratory controls.",
              "Only training data was evaluated. Calibration, policy selection and final testing remain pending."]
    return "\n".join(lines) + "\n"


def fit_and_compare(stage, X, normalized, y, groups, ids, fold_ids, eligible,
                    scores, previous, coverage, fingerprint):
    """All validation predictions use a model trained on the other four folds."""
    start = time.perf_counter()
    results = {}
    for name in MODELS[:2]:
        results[name] = summarize(y, scores[name], fold_ids)
        for metric, stats in results[name]["cv_summary"].items():
            if not np.isclose(stats["mean"], previous["models"][name]["cv_summary"][metric]["mean"],
                              atol=1e-10, rtol=1e-10):
                raise ValueError("Recomputed baseline metrics differ from the saved report.")
    paired, run_times = {}, {}
    for name in MODELS[1:]:
        print(f"Fitting {name} on the saved folds...", flush=True)
        model_start = time.perf_counter()
        matrix = normalized if name in NORMALIZED else X
        validation_scores = np.full(len(y), np.nan)
        alternative = np.full(len(y), np.nan)
        for fold in range(1, base.FOLDS + 1):
            mask = fold_ids == fold
            pair_mask = mask & eligible
            model = base.fit_model(make_model(name), matrix[~mask], y[~mask])
            validation_scores[mask] = base.positive_scores(model, matrix[mask])
            if pair_mask.any():
                alternative[pair_mask] = base.positive_scores(model, normalized[pair_mask])
            print(f"  Fold {fold}/5 complete", flush=True)
        if not np.isfinite(validation_scores).all():
            raise ValueError("Incomplete validation coverage.")
        if name == "logistic_regression":
            # Numerical libraries and patch versions can give slight rounding differences.
            # Use a newly fitted matched pair for the diagnostic, retaining saved CV scores.
            dif = np.abs(validation_scores - scores[name])
            results[name]["replay_max_abs_difference"] = float(dif.max())
            results[name]["replay_changed_predictions"] = int(np.sum(
                (validation_scores >= DIAG) != (scores[name] >= DIAG)))
        else:
            scores[name] = validation_scores
            results[name] = summarize(y, validation_scores, fold_ids)
            print(f"  Fitting the full training partition for {name}...", flush=True)
            final = base.fit_model(make_model(name), matrix, y)
            if name in ("xgboost", "normalized_xgboost"):
                final.save_model(str(stage / f"{name}.ubj"))
            else:
                joblib.dump(final, stage / f"{name}.joblib", compress=3)
            del final
        paired[name] = audit.paired_summary(validation_scores[eligible], alternative[eligible], DIAG)
        run_times[name] = round(time.perf_counter() - model_start, 3)
    with (stage / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "target", "fold", *MODELS])
        for i, row_id in enumerate(ids):
            writer.writerow([row_id, int(y[i]), int(fold_ids[i]), *[float(scores[name][i]) for name in MODELS]])
    report = {
        "experiment": "cybershield-grouped-training-comparison-v1",
        "training_rows": len(y), "domain_groups": int(np.unique(groups).size),
        "feature_count": X.shape[1], "cv_folds": base.FOLDS, "diagnostic_threshold": DIAG,
        "fold_membership_sha256": previous["fold_membership_sha256"],
        "training_sha256": fingerprint["train_split_sha256"],
        "schema_sha256": fingerprint["schema_sha256"],
        "models": results, "coverage": coverage, "homepage_check": paired,
        "homepage_check_scope": "Paired legitimate training-fold validation rows with an empty path and room for a slash.",
        "normalized_models_scope": "Exploratory controls after discovering a formatting imbalance. Apply homepage_check.normalized_vector for inference.",
        "model_times_seconds": run_times, "comparison_seconds": round(time.perf_counter() - start, 3),
        "hardware": {"machine": platform.machine(), "cpu_count": os.cpu_count(), "threads": 4},
        "checks_passed": {"saved_folds_verified": True, "domain_disjoint_cv": True,
                          "training_alignment_verified": True, "both_classes_in_each_fold": True,
                          "baseline_metrics_reproduced": True, "complete_validation_scores": True},
        "release_ready": False, "evaluation_scope": "Training-only cross-validation. No holdout evaluation.",
    }
    (stage / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (stage / "summary.txt").write_text(describe(report), encoding="utf-8")
    return report


def run(root):
    root = Path(root).resolve()
    versions = {package: metadata.version(package) for package in DEPENDENCIES}
    if versions != DEPENDENCIES or xgb.__version__ != versions[XGB_PACKAGE]:
        raise ValueError("Use the versions in ml/requirements-comparison.txt.")
    print("Verifying training features and saved baseline folds...", flush=True)
    X, y, groups, ids, _, fingerprint = base.load_training(root)
    baseline = root / "models/baselines_v1"
    fold_ids, scores, previous = baseline_predictions(baseline, y, groups, ids, fingerprint)
    destination = root / "models/comparison_v1"
    signature = {"training_files": fingerprint, "baseline_sha256": sha256_file(baseline / "run_manifest.json"),
                 "script_sha256": sha256_file(Path(__file__)), "audit_sha256": sha256_file(Path(audit.__file__)),
                 "versions": versions, "python_version": platform.python_version(),
                 "random_forest": RF, "xgboost": XGB, "logistic_regression": base.MODEL_CONFIG["logistic_regression"]}
    if destination.exists():
        saved = read_json(destination / "run_manifest.json")
        if saved["signature"] != signature:
            raise ValueError("Existing comparison used different settings. The run was preserved.")
        for filename in ARTIFACTS:
            if saved["output_sha256"].get(filename) != sha256_file(destination / filename):
                raise ValueError("A saved comparison file changed. The run was preserved.")
        print("Verified and reused the saved comparison.")
        result = read_json(destination / "comparison.json")
    else:
        print("Checking homepage formatting on training data...", flush=True)
        normalized, eligible, coverage = audit.inspect_training(
            root / "data/processed/splits/train.csv", X, y, ids)
        stage = Path(tempfile.mkdtemp(prefix=".comparison-", dir=destination.parent))
        try:
            with threadpool_limits(limits=4):
                result = fit_and_compare(stage, X, normalized, y, groups, ids, fold_ids, eligible,
                                         scores, previous, coverage, fingerprint)
            manifest = {"signature": signature,
                        "output_sha256": {name: sha256_file(stage / name) for name in ARTIFACTS}}
            (stage / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            if destination.exists():
                raise ValueError("Another comparison completed. Its files were preserved.")
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    print(describe(result))
    print("Results saved in models/comparison_v1/")
    return result


if __name__ == "__main__":
    try:
        run(Path.cwd())
    except (ValueError, KeyError, OSError, csv.Error, metadata.PackageNotFoundError) as exc:
        sys.exit(f"Comparison stopped. {exc}")
