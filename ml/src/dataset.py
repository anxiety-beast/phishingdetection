"""Download only the public UCI archive. No dataset URL is visited."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from ml.src.prepare_data import sha256_file

SOURCE = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
FILENAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
CSV_SHA = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
ARCHIVE_SHA = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"


def fetch(root):
    target = Path(root) / "data/raw" / FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urlopen(SOURCE, timeout=90) as response:
            archive = response.read(20_000_000)
        if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Unexpected UCI archive. Review the new version before training.")
        with ZipFile(io.BytesIO(archive)) as source:
            content = source.read(FILENAME)
        if hashlib.sha256(content).hexdigest() != CSV_SHA:
            raise ValueError("Dataset digest mismatch.")
        with target.open("xb") as stream:
            stream.write(content)
    if sha256_file(target) != CSV_SHA:
        raise ValueError("Existing CSV differs from the reference version. Preserved the file.")
    manifest = target.parent.parent / "dataset_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["sha256"] != CSV_SHA:
        raise ValueError("Existing dataset manifest refers to a different release.")
    if not manifest.exists():
        manifest.write_text(json.dumps({"source": SOURCE, "sha256": CSV_SHA,
            "credit": "Prasad & Chandra, PhiUSIIL, UCI Machine Learning Repository (2024)",
            "license": "CC BY 4.0"}, indent=2) + "\n")
    print("Verified the UCI dataset.")


if __name__ == "__main__":
    fetch(Path.cwd())
