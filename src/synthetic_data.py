"""Validation and deterministic selection for synthetic legitimate email data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.text_preprocessing import near_duplicate_key, normalize_email_text


REQUIRED_COLUMNS = ("subject", "body", "label", "category", "source")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def combine_subject_body(frame: pd.DataFrame) -> pd.Series:
    subject = frame["subject"].fillna("").astype(str)
    body = frame["body"].fillna("").astype(str)
    return (subject + "\n\n" + body).str.strip()


def load_reference_text(path: Path) -> pd.Series:
    """Load only the text needed to build an overlap-exclusion index."""
    frame = pd.read_csv(path, low_memory=False)
    if "text" in frame.columns:
        return frame["text"].fillna("").astype(str)
    if {"subject", "body"}.issubset(frame.columns):
        return combine_subject_body(frame)
    raise ValueError(
        f"Reference CSV {path} must contain 'text' or both 'subject' and 'body'."
    )


def stable_selection_key(record_sha256: str, seed: int) -> str:
    return sha256_text(f"{seed}:{record_sha256}")


@dataclass(frozen=True)
class PreparedSyntheticData:
    selected: pd.DataFrame
    manifest: pd.DataFrame
    report: dict


def _validate_required_values(frame: pd.DataFrame, expected_label: int) -> pd.Series:
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Synthetic CSV is missing required columns: {sorted(missing)}")

    numeric_labels = pd.to_numeric(frame["label"], errors="coerce")
    invalid_label = numeric_labels.isna() | ~numeric_labels.isin([0, 1])
    if invalid_label.any():
        rows = frame.index[invalid_label].tolist()[:10]
        raise ValueError(f"Synthetic labels must be explicit 0 or 1; invalid rows: {rows}")
    labels = numeric_labels.astype(int)
    unexpected = labels.ne(expected_label)
    if unexpected.any():
        rows = frame.index[unexpected].tolist()[:10]
        raise ValueError(
            f"This workflow expects synthetic legitimate label {expected_label}; "
            f"unexpected labels at rows: {rows}"
        )

    for column in ("category", "source"):
        invalid = frame[column].isna() | frame[column].astype(str).str.strip().eq("")
        if invalid.any():
            rows = frame.index[invalid].tolist()[:10]
            raise ValueError(f"Synthetic '{column}' must be explicit and nonempty; rows: {rows}")
    return labels


def prepare_synthetic_records(
    input_path: Path,
    training_data_path: Path,
    evaluation_exclusion_paths: Iterable[Path],
    quantity: int,
    seed: int = 42,
    expected_label: int = 0,
    reject_external_overlaps: bool = True,
) -> PreparedSyntheticData:
    """Validate, deduplicate, exclude overlaps, and select a stable subset."""
    if quantity <= 0:
        raise ValueError("Synthetic quantity must be a positive integer.")
    if expected_label not in (0, 1):
        raise ValueError("Expected label must be 0 or 1.")

    input_path = input_path.resolve()
    training_data_path = training_data_path.resolve()
    evaluation_paths = [path.resolve() for path in evaluation_exclusion_paths]
    if not input_path.is_file():
        raise FileNotFoundError(f"Synthetic CSV not found: {input_path}")
    if not training_data_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {training_data_path}")
    for path in evaluation_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation exclusion CSV not found: {path}")

    frame = pd.read_csv(input_path, low_memory=False)
    frame.insert(0, "synthetic_row", np.arange(len(frame), dtype=int))
    labels = _validate_required_values(frame, expected_label)
    frame["label"] = labels
    frame["category"] = frame["category"].astype(str).str.strip()
    frame["source"] = frame["source"].astype(str).str.strip()
    frame["text"] = combine_subject_body(frame)
    frame["normalized_text"] = frame["text"].map(normalize_email_text)
    blank = frame["normalized_text"].eq("")
    if blank.any():
        rows = frame.loc[blank, "synthetic_row"].tolist()[:10]
        raise ValueError(f"Synthetic subject/body content must be nonempty; rows: {rows}")

    frame["record_sha256"] = frame["normalized_text"].map(sha256_text)
    frame["group_sha256"] = frame["normalized_text"].map(
        lambda value: sha256_text(near_duplicate_key(value))
    )
    conflicts = frame.groupby("group_sha256")["label"].nunique().gt(1)
    if conflicts.any():
        raise ValueError(
            f"Synthetic CSV has {int(conflicts.sum())} near-duplicate groups with conflicting labels."
        )

    training_text = load_reference_text(training_data_path).map(normalize_email_text)
    training_exact = set(training_text.map(sha256_text))
    training_near = set(training_text.map(lambda value: sha256_text(near_duplicate_key(value))))

    evaluation_exact: set[str] = set()
    evaluation_near: set[str] = set()
    exclusion_inputs = []
    for path in evaluation_paths:
        reference_text = load_reference_text(path).map(normalize_email_text)
        evaluation_exact.update(reference_text.map(sha256_text))
        evaluation_near.update(
            reference_text.map(lambda value: sha256_text(near_duplicate_key(value)))
        )
        exclusion_inputs.append({"path": str(path), "sha256": sha256_file(path)})

    manifest = frame[
        [
            "synthetic_row",
            "record_sha256",
            "group_sha256",
            "label",
            "category",
            "source",
        ]
    ].copy()
    manifest["status"] = "eligible"
    manifest["selection_rank"] = pd.Series(pd.NA, index=manifest.index, dtype="Int64")

    duplicate_exact = frame.duplicated("record_sha256", keep="first")
    duplicate_near = frame.duplicated("group_sha256", keep="first") & ~duplicate_exact
    manifest.loc[duplicate_exact, "status"] = "excluded_internal_exact_duplicate"
    manifest.loc[duplicate_near, "status"] = "excluded_internal_near_duplicate"

    eligible = manifest["status"].eq("eligible")
    overlap_training_exact = eligible & manifest["record_sha256"].isin(training_exact)
    manifest.loc[overlap_training_exact, "status"] = "overlap_training_exact"
    eligible = manifest["status"].eq("eligible")
    overlap_training_near = eligible & manifest["group_sha256"].isin(training_near)
    manifest.loc[overlap_training_near, "status"] = "overlap_training_near"
    eligible = manifest["status"].eq("eligible")
    overlap_evaluation_exact = eligible & manifest["record_sha256"].isin(evaluation_exact)
    manifest.loc[overlap_evaluation_exact, "status"] = "overlap_evaluation_exact"
    eligible = manifest["status"].eq("eligible")
    overlap_evaluation_near = eligible & manifest["group_sha256"].isin(evaluation_near)
    manifest.loc[overlap_evaluation_near, "status"] = "overlap_evaluation_near"

    overlap_mask = manifest["status"].str.startswith("overlap_")
    overlap_counts = manifest.loc[overlap_mask, "status"].value_counts().to_dict()
    if reject_external_overlaps and overlap_mask.any():
        details = ", ".join(f"{key}={value}" for key, value in sorted(overlap_counts.items()))
        raise ValueError(
            "Synthetic CSV overlaps protected training/evaluation data; "
            f"remove those records before training ({details})."
        )

    eligible_indices = manifest.index[manifest["status"].eq("eligible")]
    ranks = (
        frame.loc[eligible_indices, "record_sha256"]
        .map(lambda value: stable_selection_key(value, seed))
        .sort_values(kind="stable")
        .index
    )
    if len(ranks) < quantity:
        raise ValueError(
            f"Only {len(ranks)} unique non-overlapping synthetic records are eligible; "
            f"{quantity} were requested."
        )
    ranked_indices = list(ranks)
    rank_values = pd.Series(
        range(1, len(ranked_indices) + 1), index=ranked_indices, dtype="Int64"
    )
    manifest.loc[ranked_indices, "selection_rank"] = rank_values
    selected_indices = ranked_indices[:quantity]
    manifest.loc[selected_indices, "status"] = "selected"
    manifest.loc[ranked_indices[quantity:], "status"] = "eligible_not_selected"

    output_columns = [
        "synthetic_row",
        "subject",
        "body",
        "label",
        "category",
        "source",
        "text",
        "record_sha256",
        "group_sha256",
    ]
    selected = frame.loc[selected_indices, output_columns].copy()
    selected["selection_rank"] = manifest.loc[selected_indices, "selection_rank"].astype(int)
    selected = selected.sort_values("selection_rank").reset_index(drop=True)

    status_counts = {
        str(key): int(value) for key, value in manifest["status"].value_counts().items()
    }
    report = {
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": int(len(frame)),
        },
        "training_exclusion": {
            "path": str(training_data_path),
            "sha256": sha256_file(training_data_path),
        },
        "evaluation_exclusions": exclusion_inputs,
        "required_columns": list(REQUIRED_COLUMNS),
        "expected_label": expected_label,
        "quantity_requested": quantity,
        "quantity_selected": int(len(selected)),
        "random_seed": seed,
        "selection_method": "ascending SHA-256 of '<seed>:<normalized-record-sha256>'",
        "status_counts": status_counts,
        "external_overlap_counts": {
            str(key): int(value) for key, value in overlap_counts.items()
        },
        "selected_by_category": {
            str(key): int(value) for key, value in selected["category"].value_counts().items()
        },
        "selected_by_source": {
            str(key): int(value) for key, value in selected["source"].value_counts().items()
        },
        "contains_email_bodies": False,
    }
    return PreparedSyntheticData(selected=selected, manifest=manifest, report=report)
