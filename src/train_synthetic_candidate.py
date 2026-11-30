"""Train one frozen TF-IDF + Logistic Regression candidate with synthetic data."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.synthetic_data import combine_subject_body, sha256_file, sha256_text
from src.text_preprocessing import near_duplicate_key, normalize_email_text, preprocess_for_tfidf
from src.train_candidate import dependency_versions, metrics


SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/emails.csv")
    )
    parser.add_argument(
        "--baseline-model", type=Path, default=Path("models/email_classifier.pkl")
    )
    parser.add_argument("--synthetic-data", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--ingestion-report", type=Path, required=True)
    parser.add_argument("--quantity", type=int, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def validate_prepared_synthetic(
    data_path: Path,
    manifest_path: Path,
    ingestion_report_path: Path,
    quantity: int,
) -> tuple[pd.DataFrame, dict]:
    if quantity <= 0:
        raise ValueError("Synthetic quantity must be positive.")
    for path in (data_path, manifest_path, ingestion_report_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required prepared-data input not found: {path}")

    report = json.loads(ingestion_report_path.read_text(encoding="utf-8"))
    expected_data_hash = report.get("outputs", {}).get("prepared_data", {}).get("sha256")
    expected_manifest_hash = report.get("outputs", {}).get("manifest", {}).get("sha256")
    if sha256_file(data_path) != expected_data_hash:
        raise ValueError("Prepared synthetic CSV hash does not match its ingestion report.")
    if sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError("Synthetic manifest hash does not match its ingestion report.")
    if report.get("quantity_selected") != quantity:
        raise ValueError("Requested quantity does not match the ingestion report.")

    frame = pd.read_csv(data_path, low_memory=False)
    required = {
        "synthetic_row",
        "subject",
        "body",
        "label",
        "category",
        "source",
        "text",
        "record_sha256",
        "group_sha256",
        "selection_rank",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Prepared synthetic CSV is missing columns: {sorted(missing)}")
    if len(frame) != quantity:
        raise ValueError(f"Prepared synthetic CSV has {len(frame)} rows, expected {quantity}.")
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not labels.eq(0).all():
        raise ValueError("Prepared synthetic records must all have legitimate label 0.")
    normalized = frame["text"].map(normalize_email_text)
    if normalized.eq("").any():
        raise ValueError("Prepared synthetic data contains blank normalized text.")
    combined = combine_subject_body(frame).map(normalize_email_text)
    if not combined.equals(normalized):
        raise ValueError("Prepared synthetic text does not match its subject/body fields.")
    for column in ("category", "source"):
        invalid = frame[column].isna() | frame[column].astype(str).str.strip().eq("")
        if invalid.any():
            raise ValueError(f"Prepared synthetic data contains blank '{column}' values.")
    recalculated_hashes = normalized.map(sha256_text)
    if not recalculated_hashes.equals(frame["record_sha256"]):
        raise ValueError("Prepared synthetic record hashes do not match their text.")
    recalculated_groups = normalized.map(lambda value: sha256_text(near_duplicate_key(value)))
    if not recalculated_groups.equals(frame["group_sha256"]):
        raise ValueError("Prepared synthetic group hashes do not match their text.")
    if frame["record_sha256"].duplicated().any() or frame["group_sha256"].duplicated().any():
        raise ValueError("Prepared synthetic data contains exact or near duplicates.")

    manifest = pd.read_csv(manifest_path, low_memory=False)
    selected_manifest = manifest.loc[manifest["status"].eq("selected")]
    if len(selected_manifest) != quantity:
        raise ValueError("Synthetic manifest selected-row count does not match quantity.")
    if set(selected_manifest["record_sha256"]) != set(frame["record_sha256"]):
        raise ValueError("Prepared synthetic rows do not match the selected manifest records.")
    return frame, report


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    baseline_path = args.baseline_model.resolve()
    model_path = args.model_output.resolve()
    report_dir = args.report_dir.resolve()
    synthetic_path = args.synthetic_data.resolve()
    manifest_input_path = args.synthetic_manifest.resolve()
    ingestion_report_path = args.ingestion_report.resolve()

    if model_path == baseline_path:
        raise ValueError("Candidate output must not overwrite the baseline model.")
    generated_outputs = [
        model_path,
        report_dir / "training_record.json",
        report_dir / "split_manifest.csv",
    ]
    existing = [path for path in generated_outputs if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            "Generated output exists; use --force to replace only these outputs: "
            + ", ".join(str(path) for path in existing)
        )

    baseline_hash_before = sha256_file(baseline_path)
    synthetic, ingestion_report = validate_prepared_synthetic(
        synthetic_path, manifest_input_path, ingestion_report_path, args.quantity
    )
    ingested_training_hash = ingestion_report.get("training_exclusion", {}).get("sha256")
    if ingested_training_hash != sha256_file(data_path):
        raise ValueError(
            "Ingestion overlap checks used a different original training dataset."
        )

    original = pd.read_csv(data_path, low_memory=False)
    required = {"text", "label", "source"}
    missing = required.difference(original.columns)
    if missing:
        raise ValueError(f"Original dataset is missing columns: {sorted(missing)}")
    original.insert(0, "dataset_row", np.arange(len(original), dtype=int))
    if original["text"].isna().any() or original["text"].map(normalize_email_text).eq("").any():
        raise ValueError("Original dataset contains missing or blank normalized text.")
    labels = pd.to_numeric(original["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Original dataset labels must be 0 or 1.")
    original["label"] = labels.astype(int)

    train_indices, test_indices = train_test_split(
        original.index,
        test_size=0.20,
        random_state=SEED,
        stratify=original["label"],
    )
    original_train = original.loc[train_indices].copy()
    test = original.loc[test_indices].copy()
    train_text = pd.concat(
        [original_train["text"], synthetic["text"]], ignore_index=True
    )
    train_label = pd.concat(
        [original_train["label"], synthetic["label"].astype(int)], ignore_index=True
    )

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
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    model.fit(train_text, train_label)
    predictions = model.predict(test["text"])

    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    baseline_hash_after = sha256_file(baseline_path)
    if baseline_hash_after != baseline_hash_before:
        raise RuntimeError("Baseline artifact changed during candidate training.")

    split_manifest = original[["dataset_row", "source", "label"]].copy()
    split_manifest["record_sha256"] = original["text"].map(normalize_email_text).map(sha256_text)
    split_manifest["split"] = "train"
    split_manifest.loc[test_indices, "split"] = "test"
    split_manifest_path = report_dir / "split_manifest.csv"
    split_manifest.to_csv(split_manifest_path, index=False)

    category_counts = (
        synthetic.groupby(["category", "source", "label"], observed=True)
        .size()
        .rename("rows")
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "experiment": f"synthetic_legitimate_{args.quantity}_v1",
        "created_with": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": dependency_versions(),
        },
        "inputs": {
            "original_data": {"path": str(args.data), "sha256": sha256_file(data_path)},
            "baseline_model": {
                "path": str(args.baseline_model),
                "sha256_before": baseline_hash_before,
                "sha256_after": baseline_hash_after,
            },
            "prepared_synthetic_data": {
                "path": str(args.synthetic_data),
                "sha256": sha256_file(synthetic_path),
            },
            "synthetic_manifest": {
                "path": str(args.synthetic_manifest),
                "sha256": sha256_file(manifest_input_path),
            },
            "ingestion_report": {
                "path": str(args.ingestion_report),
                "sha256": sha256_file(ingestion_report_path),
            },
        },
        "dataset": {
            "original_train_rows": int(len(original_train)),
            "synthetic_train_rows": int(len(synthetic)),
            "total_train_rows": int(len(train_text)),
            "holdout_rows": int(len(test)),
            "synthetic_composition": category_counts,
            "ingestion_status_counts": ingestion_report["status_counts"],
        },
        "split": {
            "method": "baseline-compatible stratified 80/20 split of original rows; synthetic rows added only to training",
            "random_seed": SEED,
            "manifest_path": str(split_manifest_path),
            "manifest_sha256": sha256_file(split_manifest_path),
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
            "logistic_regression": {
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": SEED,
            },
        },
        "holdout_metrics": metrics(test["label"], predictions),
        "artifact": {
            "path": str(args.model_output),
            "sha256": sha256_file(model_path),
            "bytes": model_path.stat().st_size,
        },
        "diagnostic_dataset_used_for_training": False,
    }
    training_record_path = report_dir / "training_record.json"
    training_record_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Candidate saved to {model_path}")


if __name__ == "__main__":
    main()
