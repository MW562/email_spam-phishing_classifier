"""Read-only comparison of two fitted email classifiers and their feature origins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.compare_models import comparison_delta, subgroup_metrics
from src.evaluate_classifier import (
    calculate_metrics,
    load_labeled_dataset,
    predict_rows,
    sha256_file,
)


LABEL_NAMES = {0: "legitimate", 1: "malicious"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original-training-data", type=Path, required=True)
    parser.add_argument("--synthetic-training-data", type=Path, required=True)
    parser.add_argument(
        "--template-data",
        type=Path,
        help="Optional labeled synthetic corpus with a template_id column",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=30)
    return parser.parse_args()


def require_binary_pipeline(model: Any, name: str) -> tuple[Any, Any]:
    if not hasattr(model, "named_steps"):
        raise TypeError(f"{name} is not a scikit-learn Pipeline")
    vectorizer = model.named_steps.get("tfidf")
    classifier = model.named_steps.get("classifier")
    if vectorizer is None or classifier is None:
        raise ValueError(f"{name} must contain 'tfidf' and 'classifier' steps")
    classes = [int(value) for value in classifier.classes_]
    if classes != [0, 1]:
        raise ValueError(f"{name} classes must be [0, 1]; found {classes}")
    if classifier.coef_.shape[0] != 1:
        raise ValueError(f"{name} must be a fitted binary linear classifier")
    if len(vectorizer.get_feature_names_out()) != classifier.coef_.shape[1]:
        raise ValueError(f"{name} vectorizer and classifier feature counts differ")
    return vectorizer, classifier


def json_value(value: Any) -> Any:
    if callable(value):
        return f"{value.__module__}.{value.__name__}"
    if isinstance(value, type):
        return f"{value.__module__}.{value.__name__}"
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return value


def selected_parameters(estimator: Any, names: tuple[str, ...]) -> dict[str, Any]:
    params = estimator.get_params(deep=False)
    return {name: json_value(params[name]) for name in names}


def model_configuration(model: Any) -> dict[str, Any]:
    vectorizer, classifier = require_binary_pipeline(model, "model")
    return {
        "classes_in_probability_order": [int(value) for value in model.classes_],
        "label_mapping": {"0": LABEL_NAMES[0], "1": LABEL_NAMES[1]},
        "feature_count": int(len(vectorizer.get_feature_names_out())),
        "tfidf": selected_parameters(
            vectorizer,
            (
                "analyzer", "lowercase", "strip_accents", "preprocessor",
                "ngram_range", "min_df", "max_df", "max_features", "norm",
                "sublinear_tf", "token_pattern", "stop_words",
            ),
        ),
        "logistic_regression": selected_parameters(
            classifier,
            (
                "C", "class_weight", "fit_intercept", "max_iter", "penalty",
                "random_state", "solver", "tol",
            ),
        ),
    }


def compatibility(model: Any, texts: pd.Series) -> dict[str, Any]:
    predicted = np.asarray(model.predict(texts))
    probabilities = np.asarray(model.predict_proba(texts))
    classes = np.asarray(model.classes_)
    probability_predictions = classes[np.argmax(probabilities, axis=1)]
    return {
        "predict_shape": list(predicted.shape),
        "predict_proba_shape": list(probabilities.shape),
        "predict_dtype": str(predicted.dtype),
        "predict_proba_dtype": str(probabilities.dtype),
        "classes_in_probability_order": [int(value) for value in classes],
        "predict_equals_probability_argmax": bool(
            np.array_equal(predicted, probability_predictions)
        ),
        "probability_rows_sum_to_one": bool(
            np.allclose(probabilities.sum(axis=1), 1.0)
        ),
        "maximum_probability_sum_error": float(
            np.max(np.abs(probabilities.sum(axis=1) - 1.0))
        ),
        "binary_predictions_only": bool(set(predicted.tolist()).issubset({0, 1})),
    }


def evaluate(model: Any, frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    predictions = predict_rows(model, frame)
    result = calculate_metrics(predictions)
    result["breakdowns"] = {}
    for column in ("category", "source"):
        if column in predictions.columns:
            result["breakdowns"][column] = subgroup_metrics(predictions, column)
    return result, predictions


def load_text(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    if "text" not in frame.columns:
        if "body" not in frame.columns:
            raise ValueError(f"{path} needs text, or body with optional subject")
        subject = (
            frame["subject"].fillna("").astype(str)
            if "subject" in frame.columns
            else pd.Series("", index=frame.index)
        )
        frame["text"] = (subject + "\n\n" + frame["body"].fillna("").astype(str)).str.strip()
    if frame["text"].isna().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{path} contains missing or blank text")
    frame["text"] = frame["text"].astype(str)
    return frame


def document_frequency(matrix: sparse.spmatrix) -> np.ndarray:
    return np.asarray((matrix != 0).sum(axis=0)).ravel().astype(int)


def category_concentration(
    matrix: sparse.spmatrix, categories: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    total = document_frequency(matrix)
    best_count = np.zeros(matrix.shape[1], dtype=int)
    best_name = np.full(matrix.shape[1], "", dtype=object)
    for category in categories.fillna("missing").astype(str).unique():
        mask = categories.fillna("missing").astype(str).eq(category).to_numpy()
        counts = document_frequency(matrix[mask])
        replace = counts > best_count
        best_count[replace] = counts[replace]
        best_name[replace] = category
    concentration = np.divide(
        best_count,
        total,
        out=np.zeros_like(best_count, dtype=float),
        where=total != 0,
    )
    return best_name, concentration


def feature_table(
    model: Any,
    model_name: str,
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    vectorizer, classifier = require_binary_pipeline(model, model_name)
    features = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    original_matrix = vectorizer.transform(original["text"])
    synthetic_matrix = vectorizer.transform(synthetic["text"])
    original_df = document_frequency(original_matrix)
    synthetic_df = document_frequency(synthetic_matrix)
    group_column = "template_id" if "template_id" in synthetic else "category"
    if group_column in synthetic:
        best_group, concentration = category_concentration(
            synthetic_matrix, synthetic[group_column]
        )
    else:
        best_group = np.full(len(features), "unavailable", dtype=object)
        concentration = np.zeros(len(features), dtype=float)

    indices = np.concatenate(
        [np.argsort(weights)[:top_n], np.argsort(weights)[-top_n:][::-1]]
    )
    rows = []
    for rank, index in enumerate(indices):
        predicted_class = 0 if rank < top_n else 1
        rows.append(
            {
                "model": model_name,
                "associated_class": predicted_class,
                "associated_class_name": LABEL_NAMES[predicted_class],
                "rank_within_class": rank + 1 if rank < top_n else rank - top_n + 1,
                "feature": features[index],
                "coefficient": float(weights[index]),
                "original_document_frequency": int(original_df[index]),
                "synthetic_document_frequency": int(synthetic_df[index]),
                "synthetic_group_kind": group_column if group_column in synthetic else "unavailable",
                "dominant_synthetic_group": str(best_group[index]),
                "synthetic_group_concentration": float(concentration[index]),
                "synthetic_only_in_supplied_corpora": bool(
                    synthetic_df[index] > 0 and original_df[index] == 0
                ),
            }
        )
    return pd.DataFrame(rows)


def coefficient_changes(
    baseline: Any,
    candidate: Any,
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    baseline_vectorizer, baseline_classifier = require_binary_pipeline(baseline, "baseline")
    candidate_vectorizer, candidate_classifier = require_binary_pipeline(candidate, "candidate")
    baseline_weights = dict(
        zip(baseline_vectorizer.get_feature_names_out(), baseline_classifier.coef_[0])
    )
    features = candidate_vectorizer.get_feature_names_out()
    candidate_weights = candidate_classifier.coef_[0]
    changes = np.array(
        [candidate_weights[i] - baseline_weights.get(feature, 0.0) for i, feature in enumerate(features)]
    )
    original_matrix = candidate_vectorizer.transform(original["text"])
    synthetic_matrix = candidate_vectorizer.transform(synthetic["text"])
    original_df = document_frequency(original_matrix)
    synthetic_df = document_frequency(synthetic_matrix)
    group_column = "template_id" if "template_id" in synthetic else "category"
    if group_column in synthetic:
        best_group, concentration = category_concentration(synthetic_matrix, synthetic[group_column])
    else:
        best_group = np.full(len(features), "unavailable", dtype=object)
        concentration = np.zeros(len(features), dtype=float)
    indices = np.argsort(np.abs(changes))[-top_n:][::-1]
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(indices) + 1),
            "feature": features[indices],
            "baseline_coefficient": [float(baseline_weights.get(features[i], 0.0)) for i in indices],
            "candidate_coefficient": candidate_weights[indices].astype(float),
            "candidate_minus_baseline": changes[indices].astype(float),
            "original_document_frequency": original_df[indices],
            "synthetic_document_frequency": synthetic_df[indices],
            "dominant_synthetic_group": best_group[indices],
            "synthetic_group_concentration": concentration[indices],
            "synthetic_only_in_supplied_corpora": (synthetic_df[indices] > 0) & (original_df[indices] == 0),
        }
    )


def template_artifacts(path: Path, top_n: int) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = load_text(path)
    required = {"label", "template_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Template data is missing columns: {sorted(missing)}")
    labels = pd.to_numeric(frame["label"], errors="raise").astype(int)
    if not labels.isin([0, 1]).all():
        raise ValueError("Template labels must be 0 or 1")
    vectorizer = CountVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_features=60000,
        binary=True,
    )
    matrix = vectorizer.fit_transform(frame["text"])
    features = vectorizer.get_feature_names_out()
    negative_df = document_frequency(matrix[labels.to_numpy() == 0])
    positive_df = document_frequency(matrix[labels.to_numpy() == 1])
    total_df = negative_df + positive_df
    class_purity = np.maximum(negative_df, positive_df) / total_df
    dominant_class = (positive_df > negative_df).astype(int)
    best_template, concentration = category_concentration(matrix, frame["template_id"])
    # Rank frequent, class-pure, template-concentrated tokens most highly.
    score = class_purity * concentration * np.log1p(total_df)
    eligible = (class_purity >= 0.95) & (concentration >= 0.50)
    indices = np.flatnonzero(eligible)
    indices = indices[np.argsort(score[indices])[-top_n:][::-1]]
    table = pd.DataFrame(
        {
            "rank": np.arange(1, len(indices) + 1),
            "feature": features[indices],
            "dominant_class": dominant_class[indices],
            "dominant_class_name": [LABEL_NAMES[value] for value in dominant_class[indices]],
            "legitimate_document_frequency": negative_df[indices],
            "malicious_document_frequency": positive_df[indices],
            "class_purity": class_purity[indices],
            "dominant_template": best_template[indices],
            "template_concentration": concentration[indices],
            "artifact_score": score[indices],
        }
    )
    summary = {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
        "template_count": int(frame["template_id"].nunique()),
        "features": int(len(features)),
        "class_pure_features_at_least_95_percent": int((class_purity >= 0.95).sum()),
        "class_pure_and_template_concentrated_features": int(eligible.sum()),
        "method": "descriptive document-frequency analysis only; no classifier was fitted",
    }
    return summary, table


def render_markdown(report: dict[str, Any]) -> str:
    baseline = report["evaluation"]["baseline"]
    candidate = report["evaluation"]["candidate"]
    lines = [
        "# Frozen-classifier real-world investigation",
        "",
        "No classifier was trained or modified by this diagnostic.",
        "",
        "## Independent real-world results",
        "",
        "| Metric | Original | Candidate |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("accuracy", "Accuracy"),
        ("precision_malicious", "Malicious precision"),
        ("recall_malicious", "Malicious recall"),
        ("f1_malicious", "Malicious F1"),
        ("false_positive_rate", "False-positive rate"),
        ("false_negative_rate", "False-negative rate"),
    ):
        lines.append(f"| {label} | {baseline[key]:.4%} | {candidate[key]:.4%} |")
    lines.extend(
        [
            "",
            f"Original confusion matrix `[TN, FP; FN, TP]`: `{baseline['confusion_matrix']['values']}`",
            "",
            f"Candidate confusion matrix `[TN, FP; FN, TP]`: `{candidate['confusion_matrix']['values']}`",
            "",
            "See `diagnostics.json` for configuration, compatibility checks, provenance, category breakdowns, and deltas. See the CSV files for weighted features and synthetic-template indicators.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.top_n <= 0:
        raise ValueError("--top-n must be positive")
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {args.output_dir}"
        )
    for path in (
        args.baseline_model,
        args.candidate_model,
        args.data,
        args.original_training_data,
        args.synthetic_training_data,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    frame = load_labeled_dataset(args.data)
    original = load_text(args.original_training_data)
    synthetic = load_text(args.synthetic_training_data)
    baseline = joblib.load(args.baseline_model)
    candidate = joblib.load(args.candidate_model)
    baseline_metrics, baseline_predictions = evaluate(baseline, frame)
    candidate_metrics, candidate_predictions = evaluate(candidate, frame)

    top_features = pd.concat(
        [
            feature_table(baseline, "baseline", original, synthetic, args.top_n),
            feature_table(candidate, "candidate", original, synthetic, args.top_n),
        ],
        ignore_index=True,
    )
    changes = coefficient_changes(
        baseline, candidate, original, synthetic, args.top_n * 2
    )

    report: dict[str, Any] = {
        "scope": "read-only diagnostics of frozen model artifacts",
        "label_mapping": {"0": LABEL_NAMES[0], "1": LABEL_NAMES[1]},
        "data": {
            "path": str(args.data),
            "sha256": sha256_file(args.data),
            "rows": int(len(frame)),
            "class_distribution": {
                str(value): int(count)
                for value, count in frame["label"].value_counts().sort_index().items()
            },
        },
        "models": {
            "baseline": {
                "path": str(args.baseline_model),
                "sha256": sha256_file(args.baseline_model),
                "configuration": model_configuration(baseline),
                "compatibility": compatibility(baseline, frame["text"]),
            },
            "candidate": {
                "path": str(args.candidate_model),
                "sha256": sha256_file(args.candidate_model),
                "configuration": model_configuration(candidate),
                "compatibility": compatibility(candidate, frame["text"]),
            },
        },
        "evaluation": {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "candidate_minus_baseline": comparison_delta(
                baseline_metrics, candidate_metrics
            ),
            "prediction_agreement": float(
                baseline_predictions["predicted_label"].eq(
                    candidate_predictions["predicted_label"]
                ).mean()
            ),
            "disagreement_count": int(
                baseline_predictions["predicted_label"].ne(
                    candidate_predictions["predicted_label"]
                ).sum()
            ),
        },
        "feature_diagnostics": {
            "original_training_data": {
                "path": str(args.original_training_data),
                "sha256": sha256_file(args.original_training_data),
                "rows": int(len(original)),
            },
            "supplied_synthetic_data": {
                "path": str(args.synthetic_training_data),
                "sha256": sha256_file(args.synthetic_training_data),
                "rows": int(len(synthetic)),
            },
            "top_features_file": "top_weighted_features.csv",
            "coefficient_changes_file": "largest_coefficient_changes.csv",
        },
        "privacy": {
            "contains_evaluation_email_bodies": False,
            "contains_evaluation_subjects": False,
        },
    }
    template_table = None
    if args.template_data:
        template_summary, template_table = template_artifacts(
            args.template_data, args.top_n * 2
        )
        report["template_artifact_diagnostics"] = template_summary

    args.output_dir.mkdir(parents=True)
    top_features.to_csv(args.output_dir / "top_weighted_features.csv", index=False)
    changes.to_csv(args.output_dir / "largest_coefficient_changes.csv", index=False)
    if template_table is not None:
        template_table.to_csv(
            args.output_dir / "synthetic_template_indicators.csv", index=False
        )
        report["template_artifact_diagnostics"]["indicators_file"] = (
            "synthetic_template_indicators.csv"
        )
    (args.output_dir / "diagnostics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    print(json.dumps(report["evaluation"], indent=2))
    print(f"Diagnostics written to {args.output_dir}")


if __name__ == "__main__":
    main()
