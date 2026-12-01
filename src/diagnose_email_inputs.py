"""Diagnose how email input representations affect a frozen classifier."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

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

from src.evaluate_classifier import load_labeled_dataset


DEFAULT_MODEL = Path("models/email_classifier.pkl")
DEFAULT_DATA = Path("data/evaluation/real_world.csv")
DEFAULT_OUTPUT_DIR = Path("reports/input_diagnostics")
WHITESPACE_RE = re.compile(r"\s+")

REPRESENTATION_DESCRIPTIONS = {
    "baseline": "Original subject + original body",
    "subject_only": "Original subject only",
    "body_only": "Original body only",
    "subject_cleaned_body": "Original subject + HTML-cleaned body",
    "subject_body_first_500": "Original subject + first 500 body characters",
    "subject_body_first_1500": "Original subject + first 1,500 body characters",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def combine_subject_body(subject: pd.Series, body: pd.Series) -> pd.Series:
    """Match the existing evaluation loader's exact subject/body combination."""
    clean_subject = subject.fillna("").astype(str)
    clean_body = body.fillna("").astype(str)
    return (clean_subject + "\n\n" + clean_body).str.strip()


class VisibleEmailHTMLParser(HTMLParser):
    """Extract visible email text and link destinations from HTML."""

    ignored_elements = {
        "canvas",
        "head",
        "iframe",
        "noscript",
        "object",
        "script",
        "style",
        "svg",
        "template",
    }
    block_elements = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "div",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored_depth = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        if self.ignored_depth:
            self.ignored_depth += 1
            return
        if tag in self.ignored_elements:
            self.ignored_depth = 1
            return
        if tag in self.block_elements:
            self.parts.append("\n")
        for name, value in attrs:
            if not value:
                continue
            name = name.lower()
            preserve = name in {"href", "action"} or (
                name == "src" and value.lower().startswith(("http://", "https://"))
            )
            if preserve:
                self.parts.extend((" URL ", value, " "))

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if not self.ignored_depth and tag.lower() not in self.ignored_elements:
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self.ignored_depth:
            self.ignored_depth -= 1
            return
        if tag.lower() in self.block_elements:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth:
            self.parts.append(data)


def clean_html_body(value: object) -> str:
    """Conservatively extract visible text and URLs for diagnostic use only."""
    body = "" if value is None else str(value)
    decoded = html.unescape(body)
    parser = VisibleEmailHTMLParser()
    parser.feed(decoded)
    parser.close()
    return WHITESPACE_RE.sub(" ", " ".join(parser.parts)).strip()


def build_representations(frame: pd.DataFrame) -> tuple[dict[str, pd.Series], pd.Series]:
    subject = frame["subject"].fillna("").astype(str)
    body = frame["body"].fillna("").astype(str)
    cleaned_body = body.map(clean_html_body)
    representations = {
        "baseline": combine_subject_body(subject, body),
        "subject_only": subject.str.strip(),
        "body_only": body.str.strip(),
        "subject_cleaned_body": combine_subject_body(subject, cleaned_body),
        "subject_body_first_500": combine_subject_body(subject, body.str.slice(0, 500)),
        "subject_body_first_1500": combine_subject_body(subject, body.str.slice(0, 1500)),
    }
    return representations, cleaned_body


def predict_with_malicious_probability(
    model: Any, texts: Iterable[str]
) -> tuple[np.ndarray, np.ndarray]:
    if not hasattr(model, "predict_proba"):
        raise TypeError("Classifier must implement predict_proba().")
    classes = list(model.classes_)
    if 0 not in classes or 1 not in classes:
        raise ValueError(f"Classifier classes must contain 0 and 1; found {classes}.")
    text_values = list(texts)
    predictions = np.asarray(model.predict(text_values), dtype=int)
    probabilities = np.asarray(model.predict_proba(text_values), dtype=float)
    malicious_column = classes.index(1)
    return predictions, probabilities[:, malicious_column]


def calculate_metrics(actual: Iterable[int], predicted: Iterable[int]) -> dict[str, Any]:
    actual_array = np.asarray(list(actual), dtype=int)
    predicted_array = np.asarray(list(predicted), dtype=int)
    matrix = confusion_matrix(actual_array, predicted_array, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    negative_count = true_negative + false_positive
    positive_count = true_positive + false_negative
    return {
        "rows": int(len(actual_array)),
        "accuracy": float(accuracy_score(actual_array, predicted_array)),
        "precision_malicious": float(
            precision_score(actual_array, predicted_array, pos_label=1, zero_division=0)
        ),
        "recall_malicious": float(
            recall_score(actual_array, predicted_array, pos_label=1, zero_division=0)
        ),
        "f1_malicious": float(
            f1_score(actual_array, predicted_array, pos_label=1, zero_division=0)
        ),
        "false_positives": int(false_positive),
        "false_negatives": int(false_negative),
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


def metrics_by_category(
    actual: pd.Series, predicted: np.ndarray, category: pd.Series
) -> dict[str, dict[str, Any]]:
    temporary = pd.DataFrame(
        {
            "actual": actual.to_numpy(dtype=int),
            "predicted": predicted,
            "category": category.fillna("missing").astype(str).to_numpy(),
        }
    )
    return {
        str(name): calculate_metrics(group["actual"], group["predicted"])
        for name, group in temporary.groupby("category", dropna=False, observed=True)
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def render_readme(summary: dict[str, Any]) -> str:
    lines = [
        "# Email input representation diagnostic",
        "",
        "This report compares text representations against the same frozen classifier.",
        "It is diagnostic only and does not authorize preprocessing or model deployment.",
        "No email bodies, addresses, subjects, or extracted text are stored in these reports.",
        "",
        "## Overall results",
        "",
        "| Representation | Accuracy | Precision | Recall | F1 | FP | FN | FPR | FNR | Changes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, description in REPRESENTATION_DESCRIPTIONS.items():
        result = summary["representations"][name]
        metric = result["metrics"]
        lines.append(
            "| {description} | {accuracy:.2%} | {precision:.2%} | {recall:.2%} | "
            "{f1:.2%} | {fp} | {fn} | {fpr} | {fnr} | {changes} |".format(
                description=description,
                accuracy=metric["accuracy"],
                precision=metric["precision_malicious"],
                recall=metric["recall_malicious"],
                f1=metric["f1_malicious"],
                fp=metric["false_positives"],
                fn=metric["false_negatives"],
                fpr=(
                    f"{metric['false_positive_rate']:.2%}"
                    if metric["false_positive_rate"] is not None
                    else "n/a"
                ),
                fnr=(
                    f"{metric['false_negative_rate']:.2%}"
                    if metric["false_negative_rate"] is not None
                    else "n/a"
                ),
                changes=result["prediction_changes_from_baseline"],
            )
        )
    findings = summary["findings"]
    lines.extend(
        [
            "",
            "## Diagnostic findings",
            "",
            f"- Highest accuracy: `{findings['highest_accuracy_representation']}`.",
            f"- Lowest false-positive rate: `{findings['lowest_fpr_representation']}`.",
            f"- Highest malicious recall: `{findings['highest_recall_representation']}`.",
            "- Improvements can reflect information loss as well as useful cleanup. Review false negatives and per-category results before considering any production change.",
            "- The cleaned-body representation removes markup/script/style boilerplate but deliberately preserves visible security wording and URL destinations.",
            "",
            "Detailed overall and per-category metrics are in `summary.json`. Row-level prediction/probability changes and text lengths are in `predictions.csv`.",
            "Neither file contains message content.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    data_path = args.data.resolve()
    output_dir = args.output_dir.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Evaluation data not found: {data_path}")

    model_hash_before = sha256_file(model_path)
    frame = load_labeled_dataset(data_path)
    required_columns = {"subject", "body", "label"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(
            "This diagnostic requires the actual subject/body representation columns; "
            f"missing: {sorted(missing)}; found: {list(frame.columns)}"
        )
    representations, cleaned_body = build_representations(frame)
    if not representations["baseline"].equals(frame["text"]):
        raise RuntimeError(
            "Baseline representation does not match the existing evaluation loader."
        )

    model = joblib.load(model_path)
    classes = [int(value) for value in model.classes_]
    if 0 not in classes or 1 not in classes:
        raise ValueError(f"Model classes must contain 0 and 1; found {classes}.")

    predictions_report = pd.DataFrame(
        {
            "dataset_row": frame["dataset_row"].astype(int),
            "ground_truth_label": frame["label"].astype(int),
            "category": (
                frame["category"].fillna("missing").astype(str)
                if "category" in frame.columns
                else "unavailable"
            ),
            "original_subject_length": frame["subject"].fillna("").astype(str).str.len(),
            "original_body_length": frame["body"].fillna("").astype(str).str.len(),
            "cleaned_body_length": cleaned_body.str.len(),
        }
    )
    representation_results: dict[str, dict[str, Any]] = {}
    predictions_by_name: dict[str, np.ndarray] = {}
    for name, texts in representations.items():
        predictions, malicious_probability = predict_with_malicious_probability(model, texts)
        predictions_by_name[name] = predictions
        predictions_report[f"{name}_text_length"] = texts.str.len().astype(int)
        predictions_report[f"{name}_prediction"] = predictions
        predictions_report[f"{name}_malicious_probability"] = malicious_probability
        representation_results[name] = {
            "description": REPRESENTATION_DESCRIPTIONS[name],
            "metrics": calculate_metrics(frame["label"], predictions),
            "per_category": (
                metrics_by_category(frame["label"], predictions, frame["category"])
                if "category" in frame.columns
                else {}
            ),
            "text_lengths": {
                "minimum": int(texts.str.len().min()),
                "median": float(texts.str.len().median()),
                "mean": float(texts.str.len().mean()),
                "maximum": int(texts.str.len().max()),
            },
        }

    baseline_predictions = predictions_by_name["baseline"]
    for name in representations:
        changed = predictions_by_name[name] != baseline_predictions
        predictions_report[f"{name}_changed_from_baseline"] = changed
        representation_results[name]["prediction_changes_from_baseline"] = int(changed.sum())

    lowest_fpr = min(
        representation_results,
        key=lambda name: (
            representation_results[name]["metrics"]["false_positive_rate"]
            if representation_results[name]["metrics"]["false_positive_rate"] is not None
            else float("inf")
        ),
    )
    highest_accuracy = max(
        representation_results,
        key=lambda name: representation_results[name]["metrics"]["accuracy"],
    )
    highest_recall = max(
        representation_results,
        key=lambda name: representation_results[name]["metrics"]["recall_malicious"],
    )
    model_hash_after = sha256_file(model_path)
    if model_hash_before != model_hash_after:
        raise RuntimeError("Model artifact changed during read-only diagnostics.")

    summary = {
        "purpose": "Read-only input-representation diagnostic; not a deployment recommendation",
        "model": {
            "path": str(args.model),
            "sha256_before": model_hash_before,
            "sha256_after": model_hash_after,
            "classes_in_probability_order": classes,
            "malicious_label": 1,
            "malicious_probability_column": classes.index(1),
        },
        "data": {
            "path": str(args.data),
            "sha256": sha256_file(data_path),
            "rows": int(len(frame)),
            "columns_found": [str(column) for column in frame.columns if column != "text"],
            "baseline_format": "(subject.fillna('') + '\\n\\n' + body.fillna('')).str.strip()",
        },
        "representations": representation_results,
        "findings": {
            "highest_accuracy_representation": highest_accuracy,
            "lowest_fpr_representation": lowest_fpr,
            "highest_recall_representation": highest_recall,
        },
        "privacy": {
            "reports_contain_full_email_bodies": False,
            "reports_contain_subject_text": False,
            "reports_contain_addresses_or_extracted_text": False,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    predictions_path = output_dir / "predictions.csv"
    readme_path = output_dir / "README.md"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    predictions_report.to_csv(predictions_path, index=False)
    readme_path.write_text(render_readme(summary), encoding="utf-8")
    print(json.dumps({name: result["metrics"] for name, result in representation_results.items()}, indent=2))
    print(f"Summary written to {summary_path}")
    print(f"Predictions written to {predictions_path}")
    print(f"README written to {readme_path}")


if __name__ == "__main__":
    main()
