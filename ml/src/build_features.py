"""Build fixed URL-only feature CSVs from an immutable split.

Run: python ml/src/build_features.py
Default partition is train. Other partitions can be transformed later with
--partition calibration|policy|test, without fitting any statistics here.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path

# Allows running this file directly while retaining normal package imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.src.prepare_groups import sha256_file
from ml.src.url_features import FEATURE_NAMES, feature_vector, schema_metadata

BUILD_POLICY = "fixed-url-features-v1"
PARTITIONS = ("train", "calibration", "policy", "test")
INPUT_FIELDS = ["URL", "canonical_url", "target", "domain_group"]
OUTPUT_FIELDS = ["row_id", "target", *FEATURE_NAMES]


def build_features(root, partition="train"):
    if partition not in PARTITIONS:
        raise ValueError("Unknown partition name.")
    root = Path(root).resolve()
    split_dir = root / "data/processed/splits"
    manifest_path = split_dir / "split_manifest.json"
    source = split_dir / f"{partition}.csv"
    if not manifest_path.is_file() or not source.is_file():
        raise ValueError("Saved split missing. Run prepare_splits.py from the project root first.")
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("split_policy") != "grouped-balanced-greedy-v1":
        raise ValueError("Unsupported split policy.")
    expected = split_manifest.get("partitions", {}).get(partition, {})
    source_hash = sha256_file(source)
    if source_hash != expected.get("sha256"):
        raise ValueError("Partition differs from its locked manifest. No features were written.")

    schema = schema_metadata()
    if (schema["psl_snapshot_sha256"] != split_manifest.get("psl_snapshot_sha256")
            or schema["dependencies"] != split_manifest.get("grouping_dependencies")
            or schema["canonical_policy_version"] != split_manifest.get("canonical_policy_version")):
        raise ValueError("Parser versions or domain snapshot differ from the saved split.")
    signature = {
        "build_policy": BUILD_POLICY, "partition": partition,
        "source_sha256": source_hash,
        "split_manifest_sha256": sha256_file(manifest_path),
        "schema_sha256": schema["schema_sha256"],
        "builder_sha256": sha256_file(Path(__file__)),
        "python_version": platform.python_version(),
    }
    parent = root / "data/processed/features"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / partition
    if destination.exists():
        saved_manifest = destination / "feature_manifest.json"
        if not saved_manifest.is_file():
            raise ValueError("Feature directory exists without a manifest. Inspect it; no files were overwritten.")
        saved = json.loads(saved_manifest.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise ValueError("Saved features use different data or code. No files were overwritten.")
        for name in ("features.csv", "groups.csv", "feature_schema.json"):
            if sha256_file(destination / name) != saved.get("output_sha256", {}).get(name):
                raise ValueError("A saved feature file changed. No files were overwritten.")
        print("Existing features verified and reused.")
        print(json.dumps(saved, indent=2))
        return saved

    stage = Path(tempfile.mkdtemp(prefix=".features-build-", dir=parent))
    try:
        counts, groups, row_ids, samples = Counter(), set(), set(), {}
        rows = 0
        with source.open(encoding="utf-8", newline="") as input_file, \
                (stage / "features.csv").open("w", encoding="utf-8", newline="") as output_file, \
                (stage / "groups.csv").open("w", encoding="utf-8", newline="") as group_file:
            reader = csv.DictReader(input_file)
            if reader.fieldnames != INPUT_FIELDS:
                raise ValueError("Unexpected partition CSV columns.")
            writer = csv.writer(output_file)
            writer.writerow(OUTPUT_FIELDS)
            group_writer = csv.writer(group_file)
            group_writer.writerow(["row_id", "domain_group"])
            for number, row in enumerate(reader, start=1):
                if (None in row or any(not row.get(field) for field in INPUT_FIELDS)
                        or row["target"] not in {"0", "1"}):
                    raise ValueError(f"Invalid source record at row {number}.")
                row_id = hashlib.sha256(row["canonical_url"].encode("utf-8")).hexdigest()
                if row_id in row_ids:
                    raise ValueError("Duplicate canonical row identifier in source.")
                row_ids.add(row_id)
                try:
                    vector = feature_vector(row["URL"])
                except ValueError:
                    raise ValueError(f"Feature extraction rejected source row {number}; inspect locally.") from None
                writer.writerow([row_id, row["target"], *vector])
                group_writer.writerow([row_id, row["domain_group"]])
                counts[row["target"]] += 1
                groups.add(row["domain_group"])
                rows += 1
                if rows <= 16:
                    samples[row_id] = vector
                if rows % 25000 == 0:
                    print(f"Processed {rows:,} rows...", flush=True)

        actual_counts = {"0": counts["0"], "1": counts["1"]}
        if (rows != expected.get("rows") or len(groups) != expected.get("domain_groups")
                or actual_counts != expected.get("target_counts")):
            raise ValueError("Source row, class or domain-group counts differ from the split manifest.")
        if not rows:
            raise ValueError("Empty feature dataset.")
        # CSV round-trip check against single-URL extraction, without printing URLs.
        with (stage / "features.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != OUTPUT_FIELDS:
                raise ValueError("Feature column order mismatch.")
            for record in islice(reader, len(samples)):
                vector = tuple(float(record[name]) for name in FEATURE_NAMES)
                if vector != samples[record["row_id"]]:
                    raise ValueError("Batch and single-URL feature vectors differ.")

        (stage / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "signature": signature, "partition": partition,
            "rows": rows, "domain_groups": len(groups),
            "target_counts": actual_counts,
            "feature_count": len(FEATURE_NAMES),
            "schema_version": schema["schema_version"],
            "output_sha256": {name: sha256_file(stage / name) for name in
                              ("features.csv", "groups.csv", "feature_schema.json")},
            "checks_passed": {
                "source_matches_locked_split": True,
                "all_source_rows_preserved": True,
                "class_and_group_counts_preserved": True,
                "finite_numeric_features": True,
                "unique_row_ids": True,
                "csv_single_url_parity": True,
            },
            "parity_sample_rows": len(samples),
            "model_input_columns": "Only the feature names listed in feature_schema.json",
            "excluded_from_model_input": ["row_id", "target", "domain_group", "URL", "canonical_url"],
            "training_status": "No model fitted; no scores or performance claims",
        }
        (stage / "feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise ValueError("Feature directory appeared during processing; no existing files were overwritten.")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps(manifest, indent=2))
    print(f"Saved features under: data/processed/features/{partition}/")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--partition", choices=PARTITIONS, default="train")
    args = parser.parse_args()
    try:
        build_features(args.project_root, args.partition)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Feature build failed: {exc}\n")
