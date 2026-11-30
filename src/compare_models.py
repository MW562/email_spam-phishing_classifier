"""Compare two frozen classifiers without writing email bodies to reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.evaluate_classifier import (
    calculate_metrics,
    load_labeled_dataset,
    predict_rows,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional split manifest created by train_candidate.py",
    )
    parser.add_argument("--manifest-split", default="test")
    return parser.parse_args()


def select_manifest_rows(
    frame: pd.DataFrame, manifest_path: Path, split: str
) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    required = {"dataset_row", "split", "label"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    selected = manifest.loc[manifest["split"].eq(split), ["dataset_row", "label"]]
    result = frame.loc[frame["dataset_row"].isin(selected["dataset_row"])].copy()
    expected = selected.set_index("dataset_row")["label"].sort_index()
    actual = result.set_index("dataset_row")["label"].sort_index()
    if not actual.equals(expected):
        raise ValueError("Manifest rows or labels do not match the supplied dataset")
    return result


def subgroup_metrics(predictions: pd.DataFrame, column: str) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for value, group in predictions.groupby(column, dropna=False, observed=True):
        groups[str(value)] = calculate_metrics(group)
    return groups


def evaluate(model_path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    model = joblib.load(model_path)
    predictions = predict_rows(model, frame)
    result = calculate_metrics(predictions)
    result["model_path"] = str(model_path)
    result["model_sha256"] = sha256_file(model_path)
    result["breakdowns"] = {}
    for column in ("category", "source"):
        if column in predictions.columns:
            result["breakdowns"][column] = subgroup_metrics(predictions, column)
    return result


def comparison_delta(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    numeric = (
        "accuracy",
        "precision_malicious",
        "recall_malicious",
        "f1_malicious",
        "false_positive_rate",
        "false_negative_rate",
    )
    delta = {
        key: candidate[key] - baseline[key]
        for key in numeric
        if baseline[key] is not None and candidate[key] is not None
    }
    for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
        delta[key] = (
            candidate["confusion_matrix"][key]
            - baseline["confusion_matrix"][key]
        )
    return delta


def main() -> None:
    args = parse_args()
    frame = load_labeled_dataset(args.data)
    if args.manifest:
        frame = select_manifest_rows(frame, args.manifest, args.manifest_split)

    baseline = evaluate(args.baseline_model, frame)
    candidate = evaluate(args.candidate_model, frame)
    report = {
        "data": {
            "path": str(args.data),
            "sha256": sha256_file(args.data),
            "rows": int(len(frame)),
            "manifest": str(args.manifest) if args.manifest else None,
            "manifest_sha256": sha256_file(args.manifest) if args.manifest else None,
            "manifest_split": args.manifest_split if args.manifest else None,
        },
        "baseline": baseline,
        "candidate": candidate,
        "candidate_minus_baseline": comparison_delta(baseline, candidate),
        "contains_email_bodies": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Comparison written to {args.output}")


if __name__ == "__main__":
    main()
