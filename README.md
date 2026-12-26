# CyberShield ML · Phishing URL detection

CyberShield learns from the text of a web address. It never opens a submitted link, resolves its hostname, or downloads its page. This repository contains an offline machine learning experiment.

## Run on Windows 11

Open PowerShell in this branch's project folder with 64-bit Python 3.12 installed. No virtual environment activation or Ubuntu installation is needed.

```powershell
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Cannot create Python environment" }
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r ml/requirements-comparison.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
& $python -m unittest discover -s ml/tests -v
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
foreach ($step in 'dataset','prepare_data','prepare_groups','prepare_splits','build_features','train_baselines','compare_models') {
    & $python -m "ml.src.$step"
    if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
& $python -m ml.src.reliability
if ($LASTEXITCODE -ne 0) { throw "Reliability report failed" }
Get-Content models/comparison_v1/summary.txt
```

Windows installs the standard XGBoost wheel. The comparison still requests CPU execution. Use a fresh checkout for a new experiment to preserve earlier outputs.

## Reproduce the comparison on Ubuntu

From the repository root, use Python 3.12 and a fresh virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml/requirements-comparison.txt
python -m unittest discover -s ml/tests -v
python -m ml.src.dataset
python -m ml.src.prepare_data
python -m ml.src.prepare_groups
python -m ml.src.prepare_splits
python -m ml.src.build_features
python -m ml.src.train_baselines
python -m ml.src.compare_models
python -m ml.src.reliability
cat models/comparison_v1/summary.txt
```

Only dependency installation and the dedicated dataset download need internet access. The downloader verifies the archive and CSV against the reference checksums. If you already have the original CSV, put it at `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`. The downloader checks it without fetching another copy.

## Read the reliability report

Run `python -m ml.src.reliability` after comparison. It checks the comparison JSON and prediction CSV against the run manifest. The local file `reports/reliability_v1.json` contains aggregate training validation results. Each fold has counts of missed phishing links and false alarms at the existing diagnostic cutoff.

Expected calibration error (ECE) groups scores into ten equal intervals, including 1 in the last interval. It averages the absolute gap between mean score and observed phishing fraction, weighted by interval size. Lower is better for this sample. Check bin counts and worst-fold results before interpreting a small average gap. No calibration, policy or final test data is read.

## How the experiment works

1. **Clean the labels.** Read the URL and label columns and map phishing to 1. Remove malformed addresses, exact duplicates and canonical duplicates. Exclude conflicting labels.
2. **Keep domains together.** Assign each registrable domain or IP to exactly one partition. Check every pair for overlapping domains, canonical URLs and exact URL strings.
3. **Extract 44 numeric features.** Use the same offline parser for training and scoring. Never train on the domain group, row ID, source filename or page-derived columns.
4. **Compare models.** Use five domain-disjoint folds inside training. Compare a class-prior baseline, scaled logistic regression, random forest and XGBoost. Fit scaling on each training fold. Compare average precision, recall, false positives and calibration error.
5. **Check for shortcuts.** Score equivalent spellings of the same homepage. Repeat training with consistent homepage normalization. A model that relies on the presence of a trailing slash can look unusually strong on this dataset.

| Partition | Rows | Purpose |
| --- | ---: | --- |
| Training | 152,532 | Fit and compare models |
| Calibration | 35,199 | Fit the score transformation |
| Policy | 23,467 | Select the decision rule |
| Locked test | 23,466 | Evaluate the frozen candidate |

The reference split uses seed 42 and retains 234,664 rows from 175,500 domain groups. The split manifest records counts and checksums under `data/processed/splits/`. The training comparison does not use any holdout labels. Do not overwrite an existing experiment if its settings or data change.

## Limits and data handling

The legitimate training examples are all homepages. The benchmark cannot establish a false-positive rate for legitimate articles, search results or other deep links. A low model score cannot establish safety. Keep raw data, reports containing row-level information and generated models out of Git.

Data credit — Arvind Prasad and Shalini Chandra (2024), [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project remaps labels, filters and deduplicates the records, groups domains and derives features from URL text.

## Check legitimate deep links

After comparison, run `python -m ml.src.deep_links`. This offline pilot pairs 16 manually reviewed documentation URLs from eight sites with matching root URLs and scores both using normalized XGBoost at 0.5. The source list lives in `ml/src/deep_links.py`. No URLs are fetched. The script checks training membership only and leaves all holdouts untouched.

In `reports/deep_links_v1.json`, compare `only_deep_flagged` with `only_home_flagged`. Each homepage counts once per pair. The rate is the fraction of documentation pages flagged within each training overlap group. An empty group has null rate. These examples are correlated, narrow in scope and reserved for diagnostics. Keep them out of training. A representative evaluation still needs independently reviewed content from other sectors including ordinary query URLs.

## Version 2 · domain-separated experiment

Start from this branch with the original grouped CSV, locked train split and comparison dependencies. The steps leave all V1 outputs intact.

```bash
python -m unittest discover -s ml/tests -v
python -m ml.src.v2_data
python -m ml.src.v2_train
python -m ml.src.v2_summary
```

The builder downloads a [pinned copy of malicious_phish.csv](https://huggingface.co/samikhan121/phishing-datasets/blob/ec55f598319c220fc5e3d418d94cc3d97f7d6dfd/Train/malicious_phish.csv) and checks SHA-256. It never visits listed addresses. Treat URLs as untrusted text and labels as historical observations. Keep raw data, matrices and models local. Review source terms before redistribution.

- External selection drops all domains from the original grouped corpus and documentation pilot. Only benign and phishing labels are used. The builder discards conflicting labels, removes duplicate keys and caps each new domain at 100 URLs.
- Both sources get a common HTTPS representation because many records lack schemes. This removes scheme and fragment information. Original training keys that collide after normalization are deduplicated or dropped on disagreement at fit time. The eight pilot domains are excluded from training.
- Domain hashing assigns new groups approximately 70/15/15 to training, sigmoid calibration and validation. Only the original training partition joins fitting. Existing calibration, policy and test split files are left alone. Validation covers a single historical source and does not establish performance on current traffic.
- The trainer generates 44 features, fits three classifiers and saves each model with its sigmoid calibrator in `models/experiment_v2/`. The report contains raw and adjusted metrics at a fixed diagnostic threshold of 0.5. Query rows are a subset of deep links. The documentation pilot is a regression check, not an independent test.
- If interrupted, check whether `data/processed/v2/manifest.json` exists. If so, resume with the training command. Completed model directories are preserved. Never load untrusted joblib files.

[Recorded validation results](docs/v2_validation.json) cover 44,423 URLs from 20,509 new validation domains. Training used 357,516 rows including 134,520 new benign deep links. At 0.5, calibrated Random Forest missed 4,846 of 9,852 phishing examples. Do not deploy these models or interpret a low score as assurance of safety.
