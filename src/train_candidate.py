"""Train one reproducible PhishLab candidate without replacing the baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.text_preprocessing import near_duplicate_key, normalize_email_text, preprocess_for_tfidf


DEFAULT_DATA = Path("data/processed/emails.csv")
DEFAULT_BASELINE = Path("models/email_classifier.pkl")
DEFAULT_MODEL = Path("models/email_classifier_candidate.pkl")
DEFAULT_REPORT_DIR = Path("reports/candidate")
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--baseline-model", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--force", action="store_true", help="Replace an existing candidate output")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "rows_evaluated": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_malicious": float(precision_score(actual, predicted, zero_division=0)),
        "recall_malicious": float(recall_score(actual, predicted, zero_division=0)),
        "f1_malicious": float(f1_score(actual, predicted, zero_division=0)),
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "false_negative_rate": float(fn / (tp + fn)) if tp + fn else None,
        "confusion_matrix": {
            "label_order": [0, 1],
            "values": matrix.astype(int).tolist(),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def dependency_versions() -> dict[str, str]:
    packages = [
        "cloudpickle", "joblib", "narwhals", "numpy", "pandas",
        "python-dateutil", "scikit-learn", "scipy", "six", "threadpoolctl", "tzdata",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def source_balanced_weights(frame: pd.DataFrame) -> pd.Series:
    """Balance labels, then give each source within a label equal total weight."""
    counts = frame.groupby(["label", "source"], observed=True).size()
    sources_per_label = frame.groupby("label", observed=True)["source"].nunique()
    total = len(frame)
    weights = []
    for label, source in zip(frame["label"], frame["source"]):
        group_count = counts.loc[(label, source)]
        weights.append(total / (2 * sources_per_label.loc[label] * group_count))
    return pd.Series(weights, index=frame.index, dtype=float)


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    baseline_path = args.baseline_model.resolve()
    model_path = args.model_output.resolve()
    report_dir = args.report_dir.resolve()

    if model_path == baseline_path:
        raise ValueError("Candidate output must not overwrite the baseline model.")
    if model_path.exists() and not args.force:
        raise FileExistsError(f"Candidate already exists: {model_path}; use --force to replace it")

    baseline_hash_before = sha256_file(baseline_path)
    frame = pd.read_csv(data_path, low_memory=False)
    required = {"text", "label", "source"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame.insert(0, "dataset_row", np.arange(len(frame), dtype=int))
    numeric_labels = pd.to_numeric(frame["label"], errors="coerce")
    invalid_label = numeric_labels.isna() | ~numeric_labels.isin([0, 1])
    missing_text = frame["text"].isna()
    frame["normalized_text"] = frame["text"].map(normalize_email_text)
    blank_normalized = frame["normalized_text"].eq("")
    invalid = invalid_label | missing_text | blank_normalized
    invalid_records = {
        "missing_text": int(missing_text.sum()),
        "blank_after_normalization": int(blank_normalized.sum()),
        "invalid_label": int(invalid_label.sum()),
        "excluded_total": int(invalid.sum()),
    }
    frame = frame.loc[~invalid].copy()
    frame["label"] = numeric_labels.loc[frame.index].astype(int)
    frame["group_key"] = frame["normalized_text"].map(near_duplicate_key)
    frame["group_sha256"] = frame["group_key"].map(sha256_text)
    frame["record_sha256"] = frame["normalized_text"].map(sha256_text)

    conflicting = frame.groupby("group_sha256")["label"].nunique().gt(1)
    conflicting_count = int(conflicting.sum())
    if conflicting_count:
        raise ValueError(f"Found {conflicting_count} near-duplicate groups with conflicting labels")

    # Reconstruct the baseline's original test rows for a like-for-like comparison.
    original_train_index, test_index = train_test_split(
        frame.index,
        test_size=0.20,
        random_state=SEED,
        stratify=frame["label"],
    )
    test_groups = set(frame.loc[test_index, "group_sha256"])
    original_train = frame.loc[original_train_index]
    overlap = original_train["group_sha256"].isin(test_groups)
    train = original_train.loc[~overlap].copy()
    test = frame.loc[test_index].copy()

    sample_weight = source_balanced_weights(train)
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_for_tfidf,
                    lowercase=False,
                    strip_accents=None,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight=None,
                    random_state=SEED,
                ),
            ),
        ]
    )
    model.fit(train["text"], train["label"], classifier__sample_weight=sample_weight)
    predictions = model.predict(test["text"])

    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    baseline_hash_after = sha256_file(baseline_path)
    if baseline_hash_before != baseline_hash_after:
        raise RuntimeError("Baseline model changed during candidate training")

    manifest = frame[["dataset_row", "record_sha256", "group_sha256", "source", "label"]].copy()
    manifest["split"] = "excluded"
    manifest.loc[manifest.index.isin(train.index), "split"] = "train"
    manifest.loc[manifest.index.isin(test.index), "split"] = "test"
    manifest_path = report_dir / "split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    composition = (
        manifest.groupby(["split", "source", "label"], observed=True)
        .size()
        .rename("rows")
        .reset_index()
        .to_dict(orient="records")
    )
    weight_summary = (
        train.assign(sample_weight=sample_weight)
        .groupby(["source", "label"], observed=True)
        .agg(rows=("dataset_row", "size"), per_row_weight=("sample_weight", "first"), total_weight=("sample_weight", "sum"))
        .reset_index()
        .to_dict(orient="records")
    )
    lengths = frame["normalized_text"].str.len()
    report = {
        "experiment": "normalized_source_balanced_tfidf_logistic_regression_v1",
        "created_with": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": dependency_versions(),
            "sklearn_runtime": sklearn.__version__,
        },
        "inputs": {
            "data_path": str(args.data),
            "data_sha256": sha256_file(data_path),
            "baseline_model_path": str(args.baseline_model),
            "baseline_model_sha256_before": baseline_hash_before,
            "baseline_model_sha256_after": baseline_hash_after,
        },
        "dataset": {
            "rows_loaded": int(len(frame) + invalid_records["excluded_total"]),
            "valid_rows": int(len(frame)),
            "invalid_records": invalid_records,
            "near_duplicate_groups": int(frame["group_sha256"].nunique()),
            "near_duplicate_groups_with_conflicting_labels": conflicting_count,
            "suspicious_length_counts": {
                "length_le_20": int(lengths.le(20).sum()),
                "length_gt_100000": int(lengths.gt(100000).sum()),
                "length_gt_1000000": int(lengths.gt(1000000).sum()),
            },
            "composition": composition,
        },
        "split": {
            "method": "baseline stratified test indices; candidate training relatives removed by normalized near-duplicate group",
            "test_size": 0.20,
            "random_seed": SEED,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "training_rows_excluded_for_group_overlap": int(overlap.sum()),
            "manifest_path": str(manifest_path.relative_to(Path.cwd()) if manifest_path.is_relative_to(Path.cwd()) else manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "preprocessing": [
            "decode HTML character references",
            "Unicode NFKC normalization",
            "remove Unicode Cf invisible formatting characters",
            "collapse whitespace and trim",
            "TF-IDF lowercase and Unicode accent stripping",
        ],
        "training": {
            "architecture": "word TF-IDF + binary Logistic Regression",
            "tfidf": {"ngram_range": [1, 2], "min_df": 2, "max_features": 60000},
            "logistic_regression": {"max_iter": 2000, "class_weight": None, "random_state": SEED},
            "sample_weighting": "equal class totals; equal source totals within each class",
            "weight_summary": weight_summary,
        },
        "holdout_metrics": metrics(test["label"], predictions),
        "artifact": {
            "path": str(args.model_output),
            "sha256": sha256_file(model_path),
            "bytes": model_path.stat().st_size,
        },
        "diagnostic_dataset_used": False,
    }
    report_path = report_dir / "training_record.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Candidate saved to {model_path}")
    print(f"Training record saved to {report_path}")


if __name__ == "__main__":
    main()
