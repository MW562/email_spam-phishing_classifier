"""Evaluate a fitted binary email classifier without retraining it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


LABEL_NAMES = {0: "legitimate", 1: "malicious"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an existing fitted classifier on labeled email data."
    )
    parser.add_argument("--model", type=Path, required=True, help="Fitted joblib model")
    parser.add_argument("--data", type=Path, required=True, help="Labeled CSV data")
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("reports/evaluation_metrics.json"),
        help="Destination for JSON metrics",
    )
    parser.add_argument(
        "--misclassified-output",
        type=Path,
        default=Path("reports/misclassified.csv"),
        help="Destination for misclassified examples",
    )
    parser.add_argument(
        "--split",
        choices=("all", "original-test"),
        default="all",
        help=(
            "Evaluate every row, or reconstruct the training script's stratified "
            "test indices without fitting a model"
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_labeled_dataset(path: Path) -> pd.DataFrame:
    """Load labels and create text from text or subject/body columns."""
    frame = pd.read_csv(path, low_memory=False)
    frame.insert(0, "dataset_row", np.arange(len(frame), dtype=int))

    if "label" not in frame.columns:
        raise ValueError("Evaluation CSV must contain a 'label' column.")

    if "text" in frame.columns:
        text = frame["text"]
    elif "body" in frame.columns:
        subject = (
            frame["subject"].fillna("").astype(str)
            if "subject" in frame.columns
            else pd.Series("", index=frame.index)
        )
        body = frame["body"].fillna("").astype(str)
        text = (subject + "\n\n" + body).str.strip()
        frame["text"] = text
    else:
        raise ValueError(
            "Evaluation CSV must contain 'text', or contain 'body' with an optional "
            "'subject' column."
        )

    if text.isna().any():
        rows = frame.loc[text.isna(), "dataset_row"].tolist()[:10]
        raise ValueError(f"Missing text in dataset rows: {rows}")
    if text.astype(str).str.strip().eq("").any():
        rows = frame.loc[text.astype(str).str.strip().eq(""), "dataset_row"].tolist()[:10]
        raise ValueError(f"Blank text in dataset rows: {rows}")

    numeric_labels = pd.to_numeric(frame["label"], errors="coerce")
    if numeric_labels.isna().any() or not numeric_labels.isin([0, 1]).all():
        invalid = frame.loc[
            numeric_labels.isna() | ~numeric_labels.isin([0, 1]),
            ["dataset_row", "label"],
        ].head(10)
        raise ValueError(
            "Labels must use the existing numeric scheme (0 or 1). Invalid rows:\n"
            + invalid.to_string(index=False)
        )

    frame["label"] = numeric_labels.astype(int)
    frame["text"] = frame["text"].astype(str)
    return frame


def select_evaluation_rows(
    frame: pd.DataFrame,
    split: str,
    test_size: float = 0.20,
    random_state: int = 42,
) -> pd.DataFrame:
    if split == "all":
        return frame.copy()
    if split != "original-test":
        raise ValueError(f"Unsupported split: {split}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    _, test_indices = train_test_split(
        frame.index,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["label"],
    )
    return frame.loc[test_indices].copy()


def predict_rows(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Append binary predictions, class-1 probability, and error metadata."""
    if not hasattr(model, "predict_proba"):
        raise TypeError("The fitted model must implement predict_proba().")

    classes = list(model.classes_)
    if 1 not in classes or 0 not in classes:
        raise ValueError(f"Model classes must include 0 and 1; found {classes}.")

    result = frame.copy()
    result["predicted_label"] = model.predict(result["text"]).astype(int)
    probability_column = classes.index(1)
    result["malicious_probability"] = model.predict_proba(result["text"])[
        :, probability_column
    ]
    result["prediction_confidence"] = np.where(
        result["predicted_label"].eq(1),
        result["malicious_probability"],
        1.0 - result["malicious_probability"],
    )
    result["is_error"] = result["predicted_label"].ne(result["label"])
    result["error_type"] = np.select(
        [
            result["label"].eq(0) & result["predicted_label"].eq(1),
            result["label"].eq(1) & result["predicted_label"].eq(0),
        ],
        ["false_positive", "false_negative"],
        default="",
    )
    return result


def calculate_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    actual = predictions["label"]
    predicted = predictions["predicted_label"]
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    negative_count = true_negative + false_positive
    positive_count = true_positive + false_negative
    return {
        "rows_evaluated": int(len(predictions)),
        "label_meanings": {"0": LABEL_NAMES[0], "1": LABEL_NAMES[1]},
        "class_distribution": {
            str(label): int((actual == label).sum()) for label in (0, 1)
        },
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_malicious": float(
            precision_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "recall_malicious": float(
            recall_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "f1_malicious": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
        "false_positive_rate": (
            float(false_positive / negative_count) if negative_count else None
        ),
        "false_negative_rate": (
            float(false_negative / positive_count) if positive_count else None
        ),
        "confusion_matrix": {
            "label_order": [0, 1],
            "values": matrix.astype(int).tolist(),
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        },
    }


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    frame = load_labeled_dataset(args.data)
    evaluation_rows = select_evaluation_rows(
        frame,
        split=args.split,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    model = joblib.load(args.model)
    predictions = predict_rows(model, evaluation_rows)
    metrics = calculate_metrics(predictions)
    metrics["provenance"] = {
        "model_path": str(args.model),
        "model_sha256": sha256_file(args.model),
        "data_path": str(args.data),
        "data_sha256": sha256_file(args.data),
        "split": args.split,
        "test_size": args.test_size if args.split == "original-test" else None,
        "random_state": args.random_state if args.split == "original-test" else None,
        "warning": (
            "This reconstructs row indices used by the original training script. It is "
            "held out only if this exact model was fitted on the complementary rows of "
            "this exact dataset."
            if args.split == "original-test"
            else "All supplied rows were evaluated; they may overlap the model's training data."
        ),
    }

    write_json(metrics, args.metrics_output)
    args.misclassified_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.loc[predictions["is_error"]].to_csv(
        args.misclassified_output, index=False
    )

    print(json.dumps(metrics, indent=2))
    print(f"Metrics written to {args.metrics_output}")
    print(
        f"{int(predictions['is_error'].sum())} misclassified examples written to "
        f"{args.misclassified_output}"
    )


if __name__ == "__main__":
    main()
