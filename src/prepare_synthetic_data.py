"""Validate and select synthetic legitimate email records for one experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.synthetic_data import prepare_synthetic_records, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Master synthetic CSV")
    parser.add_argument(
        "--training-data",
        type=Path,
        default=Path("data/processed/emails.csv"),
        help="Original data used only for overlap exclusion",
    )
    parser.add_argument(
        "--evaluation-exclusion",
        type=Path,
        action="append",
        required=True,
        help="Evaluation CSV to protect from overlap; repeat for multiple files",
    )
    parser.add_argument("--quantity", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument(
        "--drop-external-overlaps",
        action="store_true",
        help="Drop protected-data overlaps instead of rejecting the input",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def refuse_overwrite(paths: list[Path], force: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "Output already exists; use --force to replace only these generated outputs: "
            + ", ".join(str(path) for path in existing)
        )


def main() -> None:
    args = parse_args()
    outputs = [args.output, args.manifest_output, args.report_output]
    refuse_overwrite(outputs, args.force)
    prepared = prepare_synthetic_records(
        input_path=args.input,
        training_data_path=args.training_data,
        evaluation_exclusion_paths=args.evaluation_exclusion,
        quantity=args.quantity,
        seed=args.seed,
        expected_label=0,
        reject_external_overlaps=not args.drop_external_overlaps,
    )

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    prepared.selected.to_csv(args.output, index=False)
    prepared.manifest.to_csv(args.manifest_output, index=False)
    report = dict(prepared.report)
    report["outputs"] = {
        "prepared_data": {"path": str(args.output), "sha256": sha256_file(args.output)},
        "manifest": {
            "path": str(args.manifest_output),
            "sha256": sha256_file(args.manifest_output),
        },
    }
    args.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Prepared synthetic data written to {args.output}")


if __name__ == "__main__":
    main()
