"""Offline checks of homepage formatting in the training data."""

import csv
import hashlib
from collections import Counter
from urllib.parse import urlsplit

import numpy as np

from ml.src.url_features import feature_vector


def normalize_homepage(url):
    """Use / for a missing root path. Preserve every other URL character."""
    parts = urlsplit(url)
    if parts.path or "?" in url or "#" in url:
        return url
    return url + "/" if len(url) < 2048 else url


def normalized_vector(url):
    """Experimental view. The same function is available to future inference."""
    return feature_vector(normalize_homepage(url))


def inspect_training(source, X, y, row_ids):
    """Check row identity and build an alternative view without writing URL text."""
    normalized = X.copy()
    eligible = np.zeros(len(y), dtype=bool)
    counts = [Counter(), Counter()]
    with source.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["URL", "canonical_url", "target", "domain_group"]:
            raise ValueError("Unexpected training split columns.")
        n = 0
        for n, row in enumerate(reader, 1):
            i = n - 1
            key = hashlib.sha256(row["canonical_url"].encode("utf-8")).hexdigest()
            if n > len(y) or key != row_ids[i] or row["target"] != str(y[i]):
                raise ValueError("Training split order or labels do not match the feature files.")
            url = row["URL"]
            parts = urlsplit(url)
            count = counts[int(y[i])]
            count["rows"] += 1
            count["https"] += int(parts.scheme == "https")
            root = parts.path in ("", "/") and "?" not in url and "#" not in url
            count["homepage"] += int(root)
            count["other"] += int(not root)
            count["bare_root"] += int(root and not parts.path)
            count["slash_root"] += int(root and parts.path == "/")
            count["www_prefix"] += int(parts.hostname.startswith("www."))
            new = normalize_homepage(url)
            if new != url:
                normalized[i] = feature_vector(new)
                eligible[i] = y[i] == 0
                count["normalized_rows"] += 1
    if n != len(y):
        raise ValueError("Unexpected training split length.")
    return normalized, eligible, {name: dict(c) for name, c in
                                  zip(("legitimate", "phishing"), counts)}


def paired_summary(original, alternative, threshold=0.5):
    """Compare scores for legitimate homepage pairs using one fixed cutoff."""
    original, alternative = np.asarray(original), np.asarray(alternative)
    if original.shape != alternative.shape or not np.isfinite(original).all() or not np.isfinite(alternative).all():
        raise ValueError("Invalid paired validation scores.")
    if original.size == 0:
        return {"pairs": 0}
    before, after = original >= threshold, alternative >= threshold
    return {"pairs": len(before), "original_flags": int(before.sum()),
            "with_slash_flags": int(after.sum()), "new_flags": int((~before & after).sum()),
            "cleared_flags": int((before & ~after).sum()),
            "original_fpr": float(before.mean()), "with_slash_fpr": float(after.mean()),
            "changed_decisions": int((before != after).sum()),
            "mean_absolute_score_change": float(np.abs(original - alternative).mean())}
