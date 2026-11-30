# Synthetic legitimate email training workflow

This workflow consumes externally generated legitimate email records. It does
not generate, rewrite, or append to either the original training CSV or the
private Gmail diagnostic CSV.

## Input placement and schema

Place the generated master file at:

```text
data/synthetic/synthetic_legitimate.csv
```

It must contain these columns:

```text
subject,body,label,category,source
```

Every row must have explicit label `0`, a nonempty combination of subject and
body, and nonempty category and source values. To run both initial experiments,
the master file needs at least 1,000 unique, non-overlapping records after
deduplication.

Ingestion uses the same HTML entity, Unicode, invisible-character, and whitespace
normalization used at model inference. It deduplicates exact and conservative
near-identical records inside the synthetic file. By default, any overlap with
the original training data or protected evaluation files rejects the input. The
diagnostic file is used only to construct an exclusion fingerprint index; its
records are never added to training or used to select parameters.

## Prepare deterministic 250- and 1,000-record subsets

Run from the repository root with the pinned virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.prepare_synthetic_data `
  --input data\synthetic\synthetic_legitimate.csv `
  --evaluation-exclusion data\evaluation\real_world.csv `
  --quantity 250 `
  --output data\processed\synthetic_legitimate_250.csv `
  --manifest-output reports\synthetic_250\ingestion_manifest.csv `
  --report-output reports\synthetic_250\ingestion_report.json

.\.venv\Scripts\python.exe -m src.prepare_synthetic_data `
  --input data\synthetic\synthetic_legitimate.csv `
  --evaluation-exclusion data\evaluation\real_world.csv `
  --quantity 1000 `
  --output data\processed\synthetic_legitimate_1000.csv `
  --manifest-output reports\synthetic_1000\ingestion_manifest.csv `
  --report-output reports\synthetic_1000\ingestion_report.json
```

Both commands use seed 42. Selection is a stable hash ordering, so the 250 rows
are a deterministic subset of the 1,000 when both commands use the same master
file and seed. The manifests record source, category, original row number,
content hashes, selection rank, and exclusion reason without storing email
bodies.

## Train separate candidates

```powershell
.\.venv\Scripts\python.exe -m src.train_synthetic_candidate `
  --synthetic-data data\processed\synthetic_legitimate_250.csv `
  --synthetic-manifest reports\synthetic_250\ingestion_manifest.csv `
  --ingestion-report reports\synthetic_250\ingestion_report.json `
  --quantity 250 `
  --model-output models\email_classifier_synthetic_250.pkl `
  --report-dir reports\synthetic_250

.\.venv\Scripts\python.exe -m src.train_synthetic_candidate `
  --synthetic-data data\processed\synthetic_legitimate_1000.csv `
  --synthetic-manifest reports\synthetic_1000\ingestion_manifest.csv `
  --ingestion-report reports\synthetic_1000\ingestion_report.json `
  --quantity 1000 `
  --model-output models\email_classifier_synthetic_1000.pkl `
  --report-dir reports\synthetic_1000
```

Training verifies the prepared-data and manifest hashes before fitting. Each
candidate uses the baseline-compatible original 80/20 split, adds synthetic rows
only to the training side, and saves a separate model. Existing model artifacts
are never valid output targets and generated outputs are not overwritten unless
`--force` is explicitly supplied.

## Compare each frozen candidate with the original

Public holdout comparisons:

```powershell
.\.venv\Scripts\python.exe -m src.compare_models `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic_250.pkl `
  --data data\processed\emails.csv `
  --manifest reports\synthetic_250\split_manifest.csv `
  --output reports\synthetic_250\holdout_comparison.json

.\.venv\Scripts\python.exe -m src.compare_models `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic_1000.pkl `
  --data data\processed\emails.csv `
  --manifest reports\synthetic_1000\split_manifest.csv `
  --output reports\synthetic_1000\holdout_comparison.json
```

Frozen real-world diagnostic comparisons, run only after both candidates exist:

```powershell
.\.venv\Scripts\python.exe -m src.compare_models `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic_250.pkl `
  --data data\evaluation\real_world.csv `
  --output reports\synthetic_250\real_world_comparison.json

.\.venv\Scripts\python.exe -m src.compare_models `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic_1000.pkl `
  --data data\evaluation\real_world.csv `
  --output reports\synthetic_1000\real_world_comparison.json
```

Comparison JSON includes accuracy, malicious precision/recall/F1,
false-positive and false-negative rates, confusion matrices, candidate deltas,
and category/source breakdowns when those columns exist. It contains no email
bodies. Do not use the diagnostic results to alter these already-frozen
candidates; treat them as final measurements.
