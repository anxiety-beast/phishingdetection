"""Cache only numeric inputs and split identifiers."""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ml.src import v2_data
from ml.src.prepare_groups import sha256_file
from ml.src.url_features import feature_vector, schema_metadata

ROOT = Path("data/processed/v2")
CODES = {"original": 0, "train": 1, "calibration": 2, "validation": 3}


def encode(row):
    url, y, _, split = row
    return (*feature_vector(url), int(y), CODES[split])


def load():
    info = json.loads((ROOT / "manifest.json").read_text())
    source = ROOT / "rows.csv"
    if (sha256_file(source) != info["rows_sha256"]
            or sha256_file(Path(v2_data.__file__)) != info["builder"]):
        raise ValueError("V2 inputs changed")
    signature = dict(rows=info["rows_sha256"], schema=schema_metadata()["schema_sha256"],
                     encoding=sha256_file(Path(__file__)))
    cache = ROOT / "matrix.npy"
    meta = ROOT / "matrix.json"
    if meta.exists():
        if json.loads(meta.read_text()) != dict(signature, digest=sha256_file(cache)):
            raise ValueError("Cached input mismatch")
        data = np.load(cache, allow_pickle=False)
    else:
        print("Extracting V2 features...", flush=True)
        with source.open(encoding="utf-8", newline="") as f, Pool(4) as pool:
            chunks = []
            batch = []
            for row in pool.imap(encode, csv.reader(f), 512):
                batch.append(row)
                if len(batch) == 25000:
                    chunks.append(np.asarray(batch, dtype=np.float32))
                    batch.clear()
                    print(len(chunks) * 25000, flush=True)
            if batch:
                chunks.append(np.asarray(batch, dtype=np.float32))
            data = np.vstack(chunks)
        if not np.isfinite(data).all():
            raise ValueError("Invalid feature")
        np.save(cache, data, allow_pickle=False)
        meta.write_text(json.dumps(dict(signature, digest=sha256_file(cache))))
    return data[:, :-2], data[:, -2].astype(int), data[:, -1].astype(int), signature


if __name__ == "__main__":
    print(load()[0].shape)
