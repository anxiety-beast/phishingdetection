"""Offline paired diagnostic. Never add these reviewed examples to training."""
import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from xgboost import Booster, DMatrix

from ml.src.homepage_check import normalized_vector
from ml.src.prepare_groups import canonical_key, domain_group, sha256_file
from ml.src.url_features import _extractor, schema_metadata

# Public documentation pages reviewed individually. Labels apply only to these URLs.
PAGES = (
    "https://docs.python.org/3/library/json.html",
    "https://docs.python.org/3/library/csv.html",
    "https://developer.mozilla.org/en-US/docs/Web/HTTP",
    "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
    "https://git-scm.com/docs/git-status",
    "https://git-scm.com/docs/git-clone",
    "https://www.postgresql.org/docs/current/tutorial.html",
    "https://www.postgresql.org/docs/current/sql-select.html",
    "https://sqlite.org/lang_select.html",
    "https://sqlite.org/lang.html",
    "https://numpy.org/doc/stable/user/quickstart.html",
    "https://numpy.org/doc/stable/reference/index.html",
    "https://pandas.pydata.org/docs/user_guide/index.html",
    "https://pandas.pydata.org/docs/reference/index.html",
    "https://scikit-learn.org/stable/user_guide.html",
    "https://scikit-learn.org/stable/modules/model_evaluation.html",
)


def audit(pages, training_groups, predict):
    pairs, seen = [], set()
    for url in pages:
        key, host = canonical_key(url)
        parts = urlsplit(key)
        if key in seen or parts.path == "/":
            raise ValueError("Expected unique deep links")
        seen.add(key)
        group = domain_group(host, _extractor())
        home = f"{parts.scheme}://{parts.netloc}/"
        pairs.append((group, home, url))
    if not pairs:
        raise ValueError("Missing examples")
    matrix = np.asarray([normalized_vector(u) for _, h, d in pairs for u in (h, d)])
    scores = np.asarray(predict(matrix))
    if (scores.shape != (len(matrix),) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid model output")
    result = {}
    for name, overlap in (("unseen_in_train", False), ("seen_in_train", True)):
        selected = [(g, a >= .5, b >= .5) for (g, _, _), (a, b)
                    in zip(pairs, scores.reshape(-1, 2)) if (g in training_groups) == overlap]
        flags = sum(int(b) for _, _, b in selected)
        result[name] = dict(pages=len(selected), domains=len({g for g, _, _ in selected}),
                            deep_flags=flags, rate=flags / len(selected) if selected else None,
                            home_flags_per_pair=sum(int(a) for _, a, _ in selected),
                            only_deep_flagged=sum(int(b and not a) for _, a, b in selected),
                            only_home_flagged=sum(int(a and not b) for _, a, b in selected))
    return result


def run(root):
    folder = root / "models/comparison_v1"
    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["output_sha256"]
    for name in ("comparison.json", "normalized_xgboost.ubj"):
        if sha256_file(folder / name) != hashes[name]:
            raise ValueError(f"Changed artifact {name}")
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    train = root / "data/processed/splits/train.csv"
    if (report["training_sha256"] != sha256_file(train)
            or report["schema_sha256"] != schema_metadata()["schema_sha256"]
            or manifest["signature"]["audit_sha256"] != sha256_file(Path(__file__).with_name("homepage_check.py"))):
        raise ValueError("Training data or feature pipeline changed")
    with train.open(encoding="utf-8", newline="") as stream:
        groups = {row["domain_group"] for row in csv.DictReader(stream)}
    model = Booster(params={"nthread": 2})
    model.load_model(folder / "normalized_xgboost.ubj")
    return dict(scope="Documentation sample only. No release decision.", threshold=.5,
                model_sha256=hashes["normalized_xgboost.ubj"],
                results=audit(PAGES, groups, lambda x: model.predict(DMatrix(x, nthread=2))))


if __name__ == "__main__":
    output = json.dumps(run(Path.cwd()), indent=2, allow_nan=False)
    dest = Path("reports/deep_links_v1.json")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and dest.read_text(encoding="utf-8").strip() != output:
        raise SystemExit("Archive the previous deep link report before rerunning.")
    dest.write_text(output + "\n", encoding="utf-8")
    print(output)
