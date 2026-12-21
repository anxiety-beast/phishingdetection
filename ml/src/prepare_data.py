"""CyberShield ML: first cleaning pass, using only URL and label columns.

Run from the project root: python ml/src/prepare_data.py
This removes exact duplicates only. Canonical URL deduplication and domain
grouping must still happen BEFORE splitting or training. No URLs are fetched.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.src.url_validation import validate_url


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(project_root):
    root = Path(project_root).resolve()
    source = root / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
    if not source.is_file():
        raise ValueError("Dataset missing: data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
    source_hash = sha256_file(source)

    manifest_path = root / "data/dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("sha256") != source_hash:
            raise ValueError("Dataset differs from its manifest. Investigate before continuing.")

    # Keep labels and occurrence counts per exact URL, so every occurrence of a
    # conflicting URL is excluded, including the first one encountered.
    entries = {}
    counts = Counter()
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"URL", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain URL and label columns.")
        for row in reader:
            counts["input_rows"] += 1
            label = row.get("label")
            if label not in {"0", "1"}:
                counts["invalid_label_rows"] += 1
                continue
            url = row.get("URL")
            try:
                if not isinstance(url, str) or not 1 <= len(url) <= 2048:
                    raise ValueError("Invalid URL length")
                validate_url(url)
            except ValueError:
                counts["invalid_url_rows"] += 1
                continue

            entry = entries.setdefault(url, {"labels": set(), "count": 0})
            entry["labels"].add(label)
            entry["count"] += 1

    cleaned_path = root / "data/processed/url_dataset_exact_cleaned.csv"
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    targets = Counter()
    with cleaned_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["URL", "original_label", "target"])
        writer.writeheader()
        for url in sorted(entries):
            entry = entries[url]
            if len(entry["labels"]) != 1:
                counts["conflicting_url_groups"] += 1
                counts["conflicting_rows_excluded"] += entry["count"]
                continue
            original_label = next(iter(entry["labels"]))
            target = 1 - int(original_label)
            writer.writerow({"URL": url, "original_label": original_label, "target": target})
            counts["retained_rows"] += 1
            counts["exact_duplicate_rows_removed"] += entry["count"] - 1
            targets[str(target)] += 1

    names = ["input_rows", "invalid_label_rows", "invalid_url_rows",
             "conflicting_url_groups", "conflicting_rows_excluded",
             "exact_duplicate_rows_removed", "retained_rows"]
    report = {name: counts[name] for name in names}
    assert counts["input_rows"] == sum(counts[name] for name in [
        "invalid_label_rows", "invalid_url_rows", "conflicting_rows_excluded",
        "exact_duplicate_rows_removed", "retained_rows"])
    report.update({
        "source_sha256": source_hash,
        "output_sha256": sha256_file(cleaned_path),
        "target_counts": {"0": targets["0"], "1": targets["1"]},
        "target_meaning": {"0": "legitimate", "1": "phishing"},
        "validation": "Shared syntax validator plus 2048-character limit; no network calls",
        "deduplication": "Exact URL strings only",
        "ready_for_training": False,
        "remaining": ["Canonical URL validation and deduplication",
                      "Offline registrable-domain grouping",
                      "Group-disjoint training, calibration, policy and test splits"],
    })
    report_path = root / "reports/data_cleaning_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved: data/processed/url_dataset_exact_cleaned.csv")
    print("Saved: reports/data_cleaning_report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        prepare_data(args.project_root)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
