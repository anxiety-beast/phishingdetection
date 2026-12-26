"""Train V2 on old training domains and new training domains only."""
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from ml.src.deep_links import PAGES, audit
from ml.src.prepare_groups import sha256_file
from ml.src.v2_features import load
from ml.src.url_features import FEATURE_NAMES


def logit(p):
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def metrics(y, p):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= .5, labels=[0, 1]).ravel())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, recall=tp / (tp + fn), fpr=fp / (fp + tn),
                ap=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)))


def fit(x, y, split, folder, signature):
    models = {
        "xgboost": XGBClassifier(n_estimators=180, max_depth=5, learning_rate=.08,
                                 tree_method="hist", n_jobs=4, random_state=42),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
        "forest": RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_leaf=2,
                                         n_jobs=4, random_state=42)}
    report = dict(scope="External domain validation and diagnostic only", release_ready=False,
                  threshold=.5, inputs=signature, models={})
    train, cal, val = split < 2, split == 2, split == 3
    for mask in (train, cal, val):
        if set(y[mask]) != {0, 1}:
            raise ValueError("Both classes required")
    query = x[val, FEATURE_NAMES.index("query_length")] > 0
    deep = (x[val, FEATURE_NAMES.index("path_length")] > 1) | query
    for name, model in models.items():
        print("Fitting", name, flush=True)
        model.fit(x[train], y[train])
        cal_scores = model.predict_proba(x[cal])[:, 1]
        if np.ptp(cal_scores) == 0:
            raise ValueError("Constant predictions")
        adjust = LogisticRegression(C=1e4).fit(logit(cal_scores), y[cal])
        if adjust.coef_[0, 0] <= 0:
            raise ValueError("Invalid calibration slope")

        def score(matrix):
            return adjust.predict_proba(logit(model.predict_proba(matrix)[:, 1]))[:, 1]

        raw = model.predict_proba(x[val])[:, 1]
        result = dict(raw=metrics(y[val], raw), calibrated=metrics(y[val], score(x[val])),
                      pilot=audit(PAGES, set(), score)["unseen_in_train"])
        calibrated = score(x[val])
        for label, mask in (("deep", deep), ("home", ~deep), ("query", query)):
            result[label] = metrics(y[val][mask], calibrated[mask])
        out = folder / (name + ".joblib")
        joblib.dump((model, adjust), out)
        result["sha256"] = sha256_file(out)
        report["models"][name] = result
        print(json.dumps(result), flush=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def remove_collisions():
    """Recheck after replacing schemes, which can collapse formerly distinct V1 keys."""
    import csv
    from ml.src.v2_features import ROOT
    first = {}
    drop = set()
    with (ROOT / "rows.csv").open(encoding="utf-8", newline="") as f:
        for i, (url, label, _, source) in enumerate(csv.reader(f)):
            if source != "original":
                continue
            if url in first:
                previous, target = first[url]
                drop.add(i)
                if label != target:
                    drop.add(previous)
            else:
                first[url] = i, label
    return sorted(drop)


def main():
    dest = Path("models/experiment_v2")
    if dest.exists():
        raise SystemExit("Existing run preserved. See models/experiment_v2/report.json")
    dest.parent.mkdir(exist_ok=True)
    x, y, split, signature = load()
    drop = remove_collisions()
    signature["excluded_original_rows_after_scheme_normalization"] = len(drop)
    keep = np.ones(len(y), dtype=bool)
    keep[drop] = False
    x, y, split = x[keep], y[keep], split[keep]
    signature["training_rows"] = int((split < 2).sum())
    signature["trainer"] = sha256_file(Path(__file__))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, threadpool_limits(4):
        stage = Path(tmp) / "output"
        stage.mkdir()
        fit(x, y, split, stage, signature)
        stage.rename(dest)
    print("Saved models and validation report in", dest)


if __name__ == "__main__":
    main()
