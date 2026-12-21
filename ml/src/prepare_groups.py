"""CyberShield ML: canonical deduplication and offline domain grouping.

Install: python -m pip install tldextract==5.3.0 idna==3.11
Run from project root: python ml/src/prepare_groups.py
Inputs remain unchanged. Outputs contain URL text and belong in ignored data/.
No URL is opened, resolved or fetched. This step does not split or train.
"""

import argparse
import csv
import hashlib
import ipaddress
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from importlib import metadata, resources
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import idna
import tldextract

REQUIRED = {"tldextract": "5.3.0", "idna": "3.11"}
POLICY_VERSION = "canonical-group-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_key(url):
    """Conservative duplicate key; preserve original URL separately for features.

    Normalize scheme, IDNA host, trailing DNS dot, default port and empty path.
    Ignore fragments for leakage prevention. Keep path/query case, ordering,
    percent escapes and HTTP/HTTPS differences; do not claim full equivalence.
    """
    if not isinstance(url, str) or not 1 <= len(url) <= 2048:
        raise ValueError("invalid_length")
    if any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in url):
        raise ValueError("whitespace_or_control")
    if "\\" in url or re.search(r"%(?![0-9a-fA-F]{2})", url):
        raise ValueError("invalid_escape")
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            raise ValueError("invalid_structure")
        if parts.username is not None or parts.password is not None:
            raise ValueError("embedded_credentials")
        host = parts.hostname
        if "%" in host:
            raise ValueError("encoded_or_scoped_host")
        if ":" not in host:
            host = idna.uts46_remap(host, std3_rules=True, transitional=False)
        if host.endswith("."):
            host = host[:-1]
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if ":" in host or re.fullmatch(r"[0-9.]+", host):
                raise ValueError("ambiguous_ip")
            # Reject browser-specific numeric host spellings, such as 0x7f.1.
            last_label = host.rsplit(".", 1)[-1]
            if re.fullmatch(r"(?:[0-9]+|0[xX][0-9a-fA-F]+)", last_label):
                raise ValueError("ambiguous_ip")
            host = idna.encode(host, uts46=True, std3_rules=True).decode("ascii").lower()
            netloc = host
        else:
            host = address.compressed.lower()
            netloc = f"[{host}]" if address.version == 6 else host
        port = parts.port
        if parts.netloc.endswith(":") or port == 0:
            raise ValueError("invalid_port")
        scheme = parts.scheme.lower()
        if port is not None and port != {"http": 80, "https": 443}[scheme]:
            netloc += f":{port}"
        path = parts.path or "/"
        return urlunsplit((scheme, netloc, path, parts.query, "")), host
    except (ValueError, idna.IDNAError) as exc:
        # Avoid putting submitted URL text into error messages.
        known = {"invalid_structure", "embedded_credentials", "encoded_or_scoped_host",
                 "ambiguous_ip", "invalid_port"}
        reason = str(exc) if str(exc) in known else "invalid_host_or_port"
        raise ValueError(reason) from None


def domain_group(host, extractor):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        result = extractor(host)
        if not result.suffix or not result.domain:
            raise ValueError("unsupported_public_suffix")
        # Ignore private suffixes: tenants under a common ICANN registrable
        # domain stay together. This also limits shared-hosting template leakage.
        return "domain:" + result.top_domain_under_public_suffix
    return "ip:" + address.compressed


def prepare_groups(root):
    root = Path(root).resolve()
    versions = {name: metadata.version(name) for name in REQUIRED}
    if versions != REQUIRED:
        raise ValueError("Install the exact dependency versions listed at the top of this script.")
    source = root / "data/processed/url_dataset_exact_cleaned.csv"
    report_path = root / "reports/data_cleaning_report.json"
    if not source.is_file() or not report_path.is_file():
        raise ValueError("Run prepare_data.py from the project root first.")
    first_report = json.loads(report_path.read_text(encoding="utf-8"))
    source_hash = sha256_file(source)
    if source_hash != first_report.get("output_sha256"):
        raise ValueError("Input differs from the first cleaning report. Investigate before continuing.")
    snapshot = resources.files("tldextract").joinpath(".tld_set_snapshot").read_bytes()
    extractor = tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, fallback_to_snapshot=True,
        include_psl_private_domains=False,
    )
    entries = {}
    counts = Counter()
    rejected = Counter()
    with source.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not {"URL", "target", "original_label"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing columns in first-pass CSV.")
        for row in reader:
            counts["input_rows"] += 1
            target = row.get("target")
            original = row.get("original_label")
            if target not in {"0", "1"} or original not in {"0", "1"}:
                raise ValueError("Unexpected label values; rerun the first cleaning step.")
            if int(target) != 1 - int(original):
                raise ValueError("Label mapping mismatch; rerun the first cleaning step.")
            try:
                key, host = canonical_key(row.get("URL"))
                group = domain_group(host, extractor)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            entry = entries.setdefault(key, {
                "labels": set(), "count": 0, "url": row["URL"], "group": group,
            })
            entry["labels"].add(target)
            entry["count"] += 1
            entry["url"] = min(entry["url"], row["URL"])

    destination = root / "data/processed/url_dataset_grouped.csv"
    target_counts = Counter()
    group_counts = Counter()
    fields = ["URL", "canonical_url", "target", "domain_group"]
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for key in sorted(entries):
            entry = entries[key]
            if len(entry["labels"]) > 1:
                counts["conflicting_canonical_groups"] += 1
                counts["conflicting_rows_excluded"] += entry["count"]
                continue
            target = next(iter(entry["labels"]))
            writer.writerow({"URL": entry["url"], "canonical_url": key,
                             "target": target, "domain_group": entry["group"]})
            counts["retained_rows"] += 1
            counts["canonical_duplicate_rows_removed"] += entry["count"] - 1
            target_counts[target] += 1
            group_counts[entry["group"]] += 1

    count_fields = ["input_rows", "canonical_duplicate_rows_removed",
                    "conflicting_canonical_groups", "conflicting_rows_excluded", "retained_rows"]
    report = {name: counts[name] for name in count_fields}
    report["rejected_rows"] = sum(rejected.values())
    assert counts["input_rows"] == (counts["retained_rows"] + report["rejected_rows"]
        + counts["canonical_duplicate_rows_removed"] + counts["conflicting_rows_excluded"])
    report.update({
        "rejection_reasons": dict(sorted(rejected.items())),
        "target_counts": {"0": target_counts["0"], "1": target_counts["1"]},
        "domain_groups": len(group_counts),
        "largest_group_rows": max(group_counts.values(), default=0),
        "input_sha256": source_hash,
        "output_sha256": sha256_file(destination),
        "psl_snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
        "dependencies": versions,
        "python_version": platform.python_version(),
        "policy_version": POLICY_VERSION,
        "grouping_policy": "ICANN registrable domains; private suffixes grouped with parent; exact IPs",
        "unknown_suffix_policy": "Excluded as unsupported; not assumed to be phishing",
        "canonical_policy": "IDNA host, default port, empty path and fragment normalization; original URL preserved",
        "ready_for_training": False,
        "remaining": ["Group-disjoint train/calibration/policy/test split", "Shared feature extractor"],
    })
    output_report = root / "reports/domain_grouping_report.json"
    output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved: data/processed/url_dataset_grouped.csv")
    print("Saved: reports/domain_grouping_report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        prepare_groups(args.project_root)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Grouping failed: {exc}\n")
