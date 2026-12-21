"""CyberShield ML: deterministic domain-grouped dataset partitions.

Run from the project root: python ml/src/prepare_splits.py
Uses Python's standard library. Does not train, fetch URLs or score models.
Existing partitions are verified and reused, never overwritten by this script.
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

SEED = 42
POLICY = "grouped-balanced-greedy-v1"
FRACTIONS = {"train": 0.65, "calibration": 0.15, "policy": 0.10, "test": 0.10}
FIELDS = ["URL", "canonical_url", "target", "domain_group"]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(text):
    return hashlib.sha256(f"{SEED}\0{text}".encode("utf-8")).hexdigest()


def load_source(source):
    rows, groups, seen, seen_urls = [], {}, set(), set()
    with source.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected grouped CSV columns; use prepare_groups.py output.")
        for row in reader:
            if (None in row or any(not row.get(field) for field in FIELDS)
                    or row["target"] not in {"0", "1"}):
                raise ValueError("Malformed row or label in grouped CSV.")
            key, url, group = row["canonical_url"], row["URL"], row["domain_group"]
            if key in seen or url in seen_urls:
                raise ValueError("Duplicate URL in grouped input; rerun grouping.")
            seen.add(key)
            seen_urls.add(url)
            entry = groups.setdefault(group, {"indices": [], "counts": [0, 0]})
            entry["indices"].append(len(rows))
            entry["counts"][int(row["target"])] += 1
            rows.append(row)
    if not rows or len(groups) < len(FRACTIONS):
        raise ValueError("At least four domain groups are needed.")
    totals = [sum(entry["counts"][label] for entry in groups.values()) for label in (0, 1)]
    if not all(totals):
        raise ValueError("Both target classes are required.")
    return rows, groups, totals


def assign_groups(groups, totals):
    """Allocate largest groups first, minimizing class and row-count imbalance.

    Labels are used only for stratification. No features or model performance
    enter this choice. Ratios are approximate because groups remain intact.
    """
    current = {name: [0, 0] for name in FRACTIONS}
    assignment = {}
    ordered = sorted(groups, key=lambda group: (
        -len(groups[group]["indices"]), stable_key(group)))
    for group in ordered:
        addition = groups[group]["counts"]
        size = sum(addition)

        def cost(name):
            fraction = FRACTIONS[name]
            # Change in weighted squared error if this whole group is added.
            delta = 0.0
            for label in (0, 1):
                desired = totals[label] * fraction
                before = current[name][label]
                delta += (2 * (before - desired) * addition[label]
                          + addition[label] ** 2) / desired
            desired_rows = sum(totals) * fraction
            before_rows = sum(current[name])
            delta += 0.25 * (2 * (before_rows - desired_rows) * size
                             + size ** 2) / desired_rows
            return delta, stable_key(group + "\0" + name)

        name = min(FRACTIONS, key=cost)
        assignment[group] = name
        for label in (0, 1):
            current[name][label] += addition[label]
    if any(not all(counts) for counts in current.values()):
        raise ValueError("Could not put both classes in every split while keeping groups intact.")
    return assignment


def audit_partitions(directory, original):
    """Verify coverage, unmodified rows and all pairwise overlap checks."""
    expected = {row["canonical_url"]: row for row in original}
    seen = set()
    group_sets, canonical_sets, url_sets, summary = {}, {}, {}, {}
    for name, fraction in FRACTIONS.items():
        domains, canonicals, urls, counts = set(), set(), set(), [0, 0]
        with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != FIELDS:
                raise ValueError("Unexpected columns in a saved partition.")
            for row in reader:
                key = row.get("canonical_url")
                if key not in expected or row != expected[key] or key in seen:
                    raise ValueError("Partition contains a duplicate, modified or unexpected row.")
                seen.add(key)
                domains.add(row["domain_group"])
                canonicals.add(key)
                urls.add(row["URL"])
                counts[int(row["target"])] += 1
        if not all(counts):
            raise ValueError("A saved partition is empty or lacks one target class.")
        group_sets[name], canonical_sets[name], url_sets[name] = domains, canonicals, urls
        size = sum(counts)
        summary[name] = {
            "rows": size,
            "domain_groups": len(domains),
            "target_counts": {"0": counts[0], "1": counts[1]},
            "requested_percent": fraction * 100,
            "actual_percent": round(100 * size / len(original), 4),
            "sha256": sha256_file(directory / f"{name}.csv"),
        }
    if seen != set(expected):
        raise ValueError("Some source rows are missing from the partitions.")
    overlaps = {}
    for left, right in itertools.combinations(FRACTIONS, 2):
        checks = {
            "domain_groups": len(group_sets[left] & group_sets[right]),
            "canonical_urls": len(canonical_sets[left] & canonical_sets[right]),
            "exact_urls": len(url_sets[left] & url_sets[right]),
        }
        if any(checks.values()):
            raise ValueError("Leakage detected between partitions.")
        overlaps[f"{left}__{right}"] = checks
    return summary, overlaps


def prepare_splits(root):
    root = Path(root).resolve()
    source = root / "data/processed/url_dataset_grouped.csv"
    grouping_report = root / "reports/domain_grouping_report.json"
    if not source.is_file() or not grouping_report.is_file():
        raise ValueError("Run prepare_groups.py from the project root first.")
    source_hash = sha256_file(source)
    previous = json.loads(grouping_report.read_text(encoding="utf-8"))
    if source_hash != previous.get("output_sha256"):
        raise ValueError("Grouped input differs from its report. Investigate before continuing.")
    rows, groups, totals = load_source(source)
    if len(rows) != previous.get("retained_rows") or len(groups) != previous.get("domain_groups"):
        raise ValueError("Grouped row/group counts differ from their report.")
    destination = root / "data/processed/splits"

    if destination.exists():
        manifest_file = destination / "split_manifest.json"
        if not manifest_file.is_file():
            raise ValueError("Split directory already exists without a manifest. Inspect it; no files were overwritten.")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (manifest.get("input_sha256") != source_hash or manifest.get("seed") != SEED
                or manifest.get("split_policy") != POLICY
                or manifest.get("fractions") != FRACTIONS):
            raise ValueError("Existing split belongs to a different input or policy; no files were overwritten.")
        summary, overlaps = audit_partitions(destination, rows)
        if summary != manifest.get("partitions") or overlaps != manifest.get("pairwise_overlap"):
            raise ValueError("Saved partitions no longer match their manifest; no files were overwritten.")
        print("Existing split verified and reused. No partitions were overwritten.")
        print(json.dumps(manifest, indent=2))
        return manifest

    assignment = assign_groups(groups, totals)
    stage = Path(tempfile.mkdtemp(prefix=".splits-build-", dir=source.parent))
    try:
        for name in FRACTIONS:
            with (stage / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                # Group and canonical order make the files independent of input row order.
                for group in sorted(groups):
                    if assignment[group] == name:
                        for index in sorted(groups[group]["indices"], key=lambda i: rows[i]["canonical_url"]):
                            writer.writerow(rows[index])
        summary, overlaps = audit_partitions(stage, rows)
        manifest = {
            "split_policy": POLICY, "seed": SEED, "fractions": FRACTIONS,
            "input_sha256": source_hash, "input_rows": len(rows),
            "domain_groups": len(groups),
            "largest_group_rows": max(len(group["indices"]) for group in groups.values()),
            "grouping_policy": previous.get("grouping_policy"),
            "canonical_policy_version": previous.get("policy_version"),
            "psl_snapshot_sha256": previous.get("psl_snapshot_sha256"),
            "grouping_dependencies": previous.get("dependencies"),
            "python_version": platform.python_version(),
            "script_sha256": sha256_file(Path(__file__)),
            "partitions": summary, "pairwise_overlap": overlaps,
            "checks_passed": {"all_rows_preserved_once": True,
                              "both_classes_in_each_partition": True,
                              "no_domain_or_url_overlap": True},
            "test_policy": "Locked membership; reserve model evaluation for the final frozen candidate.",
            "ready_for_training": False,
            "remaining": ["Shared URL-only feature extractor and parity checks"],
        }
        (stage / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise ValueError("Another split directory appeared; no existing files were overwritten.")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps(manifest, indent=2))
    print("Saved: data/processed/splits/{train,calibration,policy,test}.csv")
    print("Saved: data/processed/splits/split_manifest.json")
    print("Keep these partitions fixed. Next step: shared URL-only features.")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        prepare_splits(args.project_root)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Splitting failed: {exc}\n")
