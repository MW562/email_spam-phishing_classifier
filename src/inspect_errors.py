"""Break down errors from a fitted binary email classifier without retraining it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .evaluate_classifier import (
        load_labeled_dataset,
        predict_rows,
        select_evaluation_rows,
    )
except ImportError:  # Support direct execution: python src/inspect_errors.py
    from evaluate_classifier import (
        load_labeled_dataset,
        predict_rows,
        select_evaluation_rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect classifier error patterns.")
    parser.add_argument("--model", type=Path, required=True, help="Fitted joblib model")
    parser.add_argument("--data", type=Path, required=True, help="Labeled CSV data")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/error_analysis")
    )
    parser.add_argument(
        "--split", choices=("all", "original-test"), default="all"
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--high-confidence-threshold",
        type=float,
        default=0.90,
        help="Minimum confidence in the incorrect predicted class",
    )
    return parser.parse_args()


def grouped_error_rates(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(column, dropna=False, observed=True):
        negative_count = int(group["label"].eq(0).sum())
        positive_count = int(group["label"].eq(1).sum())
        false_positives = int(group["error_type"].eq("false_positive").sum())
        false_negatives = int(group["error_type"].eq("false_negative").sum())
        errors = false_positives + false_negatives
        rows.append(
            {
                column: value,
                "rows": int(len(group)),
                "errors": errors,
                "error_rate": errors / len(group),
                "legitimate_rows": negative_count,
                "false_positives": false_positives,
                "false_positive_rate": (
                    false_positives / negative_count if negative_count else np.nan
                ),
                "malicious_rows": positive_count,
                "false_negatives": false_negatives,
                "false_negative_rate": (
                    false_negatives / positive_count if positive_count else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False)


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.high_confidence_threshold <= 1.0:
        raise ValueError("high-confidence-threshold must be between 0.5 and 1.0.")

    frame = load_labeled_dataset(args.data)
    frame = select_evaluation_rows(
        frame,
        split=args.split,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    model = joblib.load(args.model)
    predictions = predict_rows(model, frame)
    predictions["message_length"] = predictions["text"].str.len()
    predictions["length_range"] = pd.cut(
        predictions["message_length"],
        bins=[0, 250, 500, 1000, 2000, 5000, 10000, np.inf],
        labels=[
            "0-249",
            "250-499",
            "500-999",
            "1,000-1,999",
            "2,000-4,999",
            "5,000-9,999",
            "10,000+",
        ],
        right=False,
    )

    false_positives = predictions.loc[
        predictions["error_type"].eq("false_positive")
    ].sort_values("malicious_probability", ascending=False)
    false_negatives = predictions.loc[
        predictions["error_type"].eq("false_negative")
    ].sort_values("malicious_probability", ascending=True)
    high_confidence = predictions.loc[
        predictions["is_error"]
        & predictions["prediction_confidence"].ge(args.high_confidence_threshold)
    ].sort_values("prediction_confidence", ascending=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    false_positives.to_csv(args.output_dir / "false_positives.csv", index=False)
    false_negatives.to_csv(args.output_dir / "false_negatives.csv", index=False)
    high_confidence.to_csv(
        args.output_dir / "high_confidence_errors.csv", index=False
    )

    breakdown_files: dict[str, str] = {}
    for column in ("source", "category"):
        if column in predictions.columns:
            destination = args.output_dir / f"error_rates_by_{column}.csv"
            grouped_error_rates(predictions, column).to_csv(destination, index=False)
            breakdown_files[column] = str(destination)

    length_destination = args.output_dir / "error_rates_by_length.csv"
    grouped_error_rates(predictions, "length_range").to_csv(
        length_destination, index=False
    )

    summary = {
        "rows_evaluated": int(len(predictions)),
        "false_positives": int(len(false_positives)),
        "false_negatives": int(len(false_negatives)),
        "high_confidence_threshold": args.high_confidence_threshold,
        "high_confidence_errors": int(len(high_confidence)),
        "metadata_breakdowns_created": breakdown_files,
        "length_breakdown": str(length_destination),
        "split": args.split,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Error-analysis files written to {args.output_dir}")


if __name__ == "__main__":
    main()
