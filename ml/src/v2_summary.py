"""Show validation metrics without deserializing model files."""
import json
from pathlib import Path

from ml.src.prepare_groups import sha256_file


def main():
    folder = Path("models/experiment_v2")
    report = json.loads((folder / "report.json").read_text())
    print("External validation | threshold 0.5 | sigmoid calibration")
    print("Model        Recall      FPR   Deep FPR  Query FPR  Brier raw -> adjusted   Pilot flags")
    for name, item in report["models"].items():
        if sha256_file(folder / (name + ".joblib")) != item["sha256"]:
            raise ValueError("Model changed since validation")
        m = item["calibrated"]
        print(f"{name:<11} {m['recall']:7.2%}  {m['fpr']:7.2%}  {item['deep']['fpr']:8.2%}  "
              f"{item['query']['fpr']:9.2%}  {item['raw']['brier']:.5f} -> {m['brier']:.5f}       "
              f"{item['pilot']['deep_flags']}/{item['pilot']['pages']}")
    print("Pilot uses familiar documentation examples. No locked test evaluation.")


if __name__ == "__main__":
    main()
