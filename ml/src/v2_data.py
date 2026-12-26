"""Build a separate, reproducible V2 experiment without visiting any listed URL."""
import csv
import hashlib
import json
import re
from http.client import IncompleteRead
import tempfile
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from ml.src.deep_links import PAGES
from ml.src.prepare_groups import canonical_key, domain_group, sha256_file
from ml.src.url_features import _extractor

SOURCE = ("https://huggingface.co/samikhan121/phishing-datasets/resolve/"
          "ec55f598319c220fc5e3d418d94cc3d97f7d6dfd/Train/malicious_phish.csv")
DIGEST = "d83ce942075dd63ed4d11560cfdcd9d512caa3d680e292f22cab484e8f074d01"
GROUPED = "86825fb5575cc389d5455ee0e26f4c88cf92864ab8c4f0bebe7f8d8c6f929c66"
TRAIN = "8bd6619bdf3b112ece8d79b093696f1daa88d390ccf82d67402c234e12b48bb4"


def fetch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(SOURCE, timeout=120) as response:
                    data = response.read(46_000_000)
                if hashlib.sha256(data).hexdigest() != DIGEST:
                    raise ValueError("Incomplete or changed dataset")
                break
            except (OSError, ValueError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        with path.open("xb") as stream:
            stream.write(data)
    if sha256_file(path) != DIGEST:
        raise ValueError("Unexpected external file, original preserved")


def normalize(raw):
    # Scheme is frequently absent in the external corpus. Neutralize it in BOTH sources.
    raw = raw.strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    elif not raw.lower().startswith(("https://", "http://")):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
            raise ValueError("Unsupported scheme")
        raw = "https://" + raw
    key, host = canonical_key(raw)
    return "https:" + key.split(":", 1)[1], domain_group(host, _extractor())


def parse(row):
    try:
        url, group = normalize(row["url"])
        return url, group, row["type"]
    except ValueError:
        return None


def bucket(group):
    n = int(hashlib.sha256(("v2|" + group).encode()).hexdigest(), 16) % 100
    return "train" if n < 70 else "calibration" if n < 85 else "validation"


def select(records, reserved, counts):
    unique = {}
    for record in records:
        if record is None:
            counts["invalid"] += 1
            continue
        url, group, label = record
        if group in reserved:
            counts["reserved"] += 1
            continue
        if url in unique:
            counts["duplicate"] += 1
            if unique[url][1] != label:
                unique[url] = (group, "conflict")
        else:
            unique[url] = (group, label)
    sizes = Counter()
    for url in sorted(unique, key=lambda s: hashlib.sha256(s.encode()).digest()):
        group, label = unique[url]
        if label not in ("benign", "phishing"):
            counts[label] += 1
            continue
        if sizes[group] >= 100:
            counts["domain_cap"] += 1
            continue
        sizes[group] += 1
        yield url, int(label == "phishing"), group, bucket(group)


def build():
    dest = Path("data/processed/v2")
    if dest.exists():
        raise SystemExit("V2 data exists. Preserved. Run python -m ml.src.v2_train")
    external = Path("data/raw/malicious_phish.csv")
    grouped = dest.parent / "url_dataset_grouped.csv"
    train = dest.parent / "splits/train.csv"
    if sha256_file(grouped) != GROUPED or sha256_file(train) != TRAIN:
        raise ValueError("Expected locked V1 inputs")
    fetch(external)
    pilot = {normalize(u)[1] for u in PAGES}
    with grouped.open(encoding="utf-8", newline="") as f:
        reserved = pilot | {r["domain_group"] for r in csv.DictReader(f)}
    counts = Counter()
    print("Checking external labels, duplicates and domain overlap...", flush=True)
    with external.open(encoding="utf-8-sig", newline="") as f, Pool(4) as pool:
        rows = list(select(pool.imap(parse, csv.DictReader(f), 1000), reserved, counts))
    with train.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["domain_group"] not in pilot:
                rows.append((normalize(r["URL"])[0], int(r["target"]), r["domain_group"], "original"))
    coverage = defaultdict(Counter)
    membership = {}
    for url, y, g, split in rows:
        if membership.setdefault(g, split) != split:
            raise ValueError("Domain overlap")
        parts = urlsplit(url)
        kind = "deep" if parts.path != "/" or parts.query else "home"
        coverage[split][f"{y}_{kind}"] += 1
        if parts.query:
            coverage[split][f"{y}_query"] += 1
    if coverage["train"]["0_deep"] < 50000:
        raise ValueError("Insufficient legitimate training paths")
    for split in ("train", "calibration", "validation"):
        if not all(coverage[split][f"{y}_deep"] for y in (0, 1)):
            raise ValueError("Missing class")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "build"
        stage.mkdir()
        path = stage / "rows.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
        report = dict(source=SOURCE, external_sha256=DIGEST, rows_sha256=sha256_file(path),
                      coverage=coverage, excluded=counts, domains=Counter(membership.values()),
                      builder=sha256_file(Path(__file__)))
        (stage / "manifest.json").write_text(json.dumps(report, indent=2))
        stage.rename(dest)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
