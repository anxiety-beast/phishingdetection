"""Offline reliability diagnostics on training out-of-fold scores only."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path


def analyze(folder):
    hashes = json.loads((folder / "run_manifest.json").read_text("utf-8"))["output_sha256"]

    def verified(name):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        return data.decode("utf-8")

    report = json.loads(verified("comparison.json"))
    if report["experiment"] != "cybershield-grouped-training-comparison-v1":
        raise ValueError("Unsupported experiment")
    cutoff = report["diagnostic_threshold"]
    if not 0 < cutoff < 1:
        raise ValueError("Bad diagnostic threshold")
    models = report["models"]
    rows = csv.DictReader(io.StringIO(verified("oof_predictions.csv")))
    expected = {"row_id", "target", "fold", *models}
    if not models or set(rows.fieldnames or []) != expected or len(rows.fieldnames) != len(expected):
        raise ValueError("Prediction columns differ from comparison")
    bins = {name: [[0, 0, 0.0] for _ in range(10)] for name in models}
    folds = {str(i): [0, 0] for i in range(1, report["cv_folds"] + 1)}
    errors = {name: {k: [0, 0] for k in folds} for name in models}
    seen = set()
    for row in rows:
        key, fold = row["row_id"], row["fold"]
        if (None in row or None in row.values() or not key.strip() or key in seen
                or fold not in folds or row["target"] not in ("0", "1")):
            raise ValueError("Invalid or duplicate prediction row")
        seen.add(key)
        y = int(row["target"])
        folds[fold][y] += 1
        for name in models:
            p = float(row[name])
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f"Invalid score for {name}")
            cell = bins[name][min(int(p * 10), 9)]
            cell[0] += 1
            cell[1] += y
            cell[2] += p
            errors[name][fold][y] += int((p >= cutoff) != y)
    if len(seen) != report["training_rows"] or not folds or any(min(v) == 0 for v in folds.values()):
        raise ValueError("Incomplete training coverage")
    result = {}
    for name, cells in bins.items():
        curve = [{"lower": i / 10, "upper": (i + 1) / 10, "count": n,
                  "mean_score": total / n, "phishing_fraction": pos / n}
                 for i, (n, pos, total) in enumerate(cells) if n]
        stats = {}
        for fold, (fp, fn) in errors[name].items():
            neg, pos = folds[fold]
            stats[fold] = {"fp": fp, "fn": fn, "tp": pos - fn, "tn": neg - fp,
                           "recall": (pos - fn) / pos, "false_positive_rate": fp / neg}
        result[name] = {
            "bins": curve, "folds": stats,
            "ece": sum(abs(total - pos) for n, pos, total in cells) / len(seen),
            "lowest_recall": min(v["recall"] for v in stats.values()),
            "highest_fpr": max(v["false_positive_rate"] for v in stats.values())}
    return {"scope": "Training only. No release decision.", "threshold": cutoff,
            "rows": len(seen), "coverage": report["coverage"],
            "prediction_sha256": hashes["oof_predictions.csv"], "models": result}


def main():
    result = analyze(Path("models/comparison_v1"))
    dest = Path("reports/reliability_v1.json")
    dest.parent.mkdir(exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text("utf-8") != payload:
            raise ValueError("Archive the previous reliability report before rerunning")
    else:
        with dest.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print("Training only         ECE     Lowest recall    Highest FPR")
    for name, m in result["models"].items():
        print(f"{name:<22} {m['ece']:6.2%} {m['lowest_recall']:13.2%} {m['highest_fpr']:14.2%}")
    if not result["coverage"]["legitimate"]["other"]:
        print("No legitimate deep links. Their false positive rate is unknown.")
    print(dest)


if __name__ == "__main__":
    main()
