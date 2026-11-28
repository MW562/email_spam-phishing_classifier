# Phase 1 model-evaluation audit

Audit date: 2026-11-28

This phase did not retrain the classifier, change labels, modify the fitted model,
or modify any PhishLab code.

## Pipeline and label audit

`src/prepare_data.py` reads every CSV in `data/raw`, detects subject/body/label
columns by a small case-insensitive name list, fills missing subject or body values
with an empty string, and constructs `text` as `subject + "\n\n" + body`. It maps
the following labels:

- `0`: `0`, safe, safe email, ham, legitimate, legit
- `1`: `1`, spam, phishing, phishing email, malicious

It drops unrecognized labels and empty combined text, converts labels to integers,
and removes exact duplicate `text` values while keeping the first occurrence. It
then writes `text,label,source` to `data/processed/emails.csv`. The raw-file glob
order is not explicitly sorted, so rebuilding the processed CSV could change row
order and which duplicate is retained on a different filesystem.

The important semantic limitation is intentional in this phase: unsolicited spam
and credential-stealing phishing are one positive class. A legitimate-looking
newsletter can share the vocabulary and formatting of training spam, and a score
for class 1 cannot say whether the model detected spam, phishing, or another form
of maliciousness.

`src/train_classifier.py` drops missing text/labels, then uses an 80/20 stratified
random split with `random_state=42`. Its pipeline is:

- `TfidfVectorizer`: lowercase, Unicode accent stripping, word unigrams and
  bigrams, `min_df=2`, `max_features=60000`; other settings are scikit-learn
  defaults (including L2 normalization and no stop-word list).
- `LogisticRegression`: `class_weight="balanced"`, `max_iter=2000`; other settings
  are defaults. The serialized estimator reports `C=1.0`, `solver="lbfgs"`, and 16
  optimization iterations.

The training script reports accuracy, scikit-learn's per-class classification
report, and a confusion matrix at the default decision threshold. It does not save
the test rows, row IDs, predictions, package versions, input hashes, or probability
metrics. It fits and saves a 60,000-feature pipeline.

The pinned environment contains pandas 3.0.5, scikit-learn 1.9.0, and joblib 1.6.0.
The existing artifact is a fitted scikit-learn `Pipeline` with classes `[0, 1]`.

## Processed-data findings

The processed CSV SHA-256 is
`172039a794ded14edc4ea0a4720e6af7b6682b502bfd4db3679443195e79bdcd`.
It has 40,437 rows, three columns, no missing values, no blank texts, no invalid
labels, and no exact duplicate texts.

| Source | Legitimate (0) | Malicious (1) | Total | Positive rate |
|---|---:|---:|---:|---:|
| Enron | 15,791 | 13,954 | 29,745 | 46.91% |
| Nazario | 0 | 1,564 | 1,564 | 100.00% |
| Nigerian_Fraud | 0 | 3,319 | 3,319 | 100.00% |
| SpamAssasin | 4,091 | 1,718 | 5,809 | 29.57% |
| **Total** | **19,882** | **20,555** | **40,437** | **50.83%** |

The raw inputs contain 40,473 rows. There are 36 exact duplicate groups containing
72 rows (22 groups in Enron, one in Nazario, and 13 in Nigerian_Fraud); the existing
preparation step retains one row per group, explaining the 36-row reduction. No
exact-match group has conflicting labels.

Near-duplicate checks were conservative normalization heuristics, not an exhaustive
semantic similarity search:

- Case-folding and collapsing whitespace finds 369 duplicate groups / 740 rows in
  the processed data.
- Removing case, whitespace, and punctuation finds 697 groups / 1,410 rows.
- No group found by either normalization has inconsistent labels.
- With the original random split, 114 whitespace-normalized groups cross train/test.
  Under punctuation-insensitive normalization, 214 groups cross the split,
  affecting 214 test rows and 221 training rows. This is possible performance
  leakage because variants of essentially the same message can appear on both
  sides.
- Two whitespace-normalized groups occur across Enron and SpamAssasin; the more
  aggressive normalization finds 253 cross-source groups. Cross-corpus overlap is
  therefore present.

Potentially suspicious records and quality risks:

- Message length ranges from 4 to 4,599,695 characters; the median is 893, the 99th
  percentile is about 11,399, and 11 records have 20 or fewer characters.
- A 4.6-million-character Nazario row begins with mailbox-internal text explicitly
  saying it is not a real message, yet it is labeled 1. Another Nazario row is over
  one million characters. These may be concatenated mailbox artifacts rather than
  ordinary emails.
- Raw metadata has missing values: Enron has 198 missing subjects; Nazario has 96
  missing receivers, one date, and four subjects; Nigerian_Fraud has 331 missing
  senders, 1,324 receivers, 482 dates, and 39 subjects; SpamAssasin has 210 missing
  receivers, 16 subjects, and one body. Preparation fills only subject/body and
  discards the other metadata.
- Nazario and Nigerian_Fraud contain no negative examples. Source is consequently
  strongly associated with label, even though the `source` column itself is not a
  model feature.
- The strongest legitimate coefficients include `enron`, personal names, years
  2000-2002, Houston/energy vocabulary, and Enron-specific tokens. Strong malicious
  coefficients include `account`, `click here`, `online`, `remove`, `bank`, years
  2004-2005, and marketing vocabulary. This indicates organization, era, and corpus
  artifacts in addition to general threat signals.
- Exact/normalized matching found no label conflicts, but that does not validate
  semantic ground truth. The merged spam/phishing target and the suspicious
  records need manual review before any later relabeling decision.

No records were deleted, changed, or relabeled during this audit.

## Existing-model evaluation

The model SHA-256 is
`4c03d91e6d74021715076cf732da80e03e859c9af9daf8319942d83bc7cd30f0`.
Using the committed processed CSV, `train_test_split` can reconstruct the original
test row indices without fitting anything. The existing artifact was evaluated on
those 8,088 rows:

| Metric | Result |
|---|---:|
| Accuracy | 0.985163 (98.5163%) |
| Malicious-class precision | 0.982354 |
| Malicious-class recall | 0.988567 |
| Malicious-class F1 | 0.985451 |
| False-positive rate | 0.018356 (1.8356%) |
| False-negative rate | 0.011433 (1.1433%) |

The confusion matrix (rows are actual `[0, 1]`, columns predicted `[0, 1]`) is
`[[3904, 73], [47, 4064]]`.

This is a reconstruction of the original held-out evaluation, not a new independent
test. Its validity depends on the model having been fitted on the complementary
rows of this exact hashed CSV. The repository has no saved split manifest or model
metadata that proves that relationship by itself. Also, near-duplicate variants
cross the random split. Results from all 40,437 rows would include training examples
and must not be presented as held-out performance.

By source, the reconstructed test error rate is 2.34% for SpamAssasin, 1.53% for
Nazario, 1.45% for Enron, and 0.28% for Nigerian_Fraud. Source-level false-positive
rates cannot be computed for Nazario or Nigerian_Fraud because neither has label-0
examples. Short messages (0-249 characters) have the highest populated length-bin
error rate at 3.93% and a 4.60% false-positive rate.

There are five incorrect predictions with at least 90% confidence, all false
positives. They include a Citibank account-registration message, retail offers, a
digital-music welcome message, and newsletter/promotional content. This is
consistent with the reported real-world false-positive mode, but these public
corpus examples are not a substitute for a manually verified Gmail test set.

Detailed outputs are in `reports/original_holdout`.

## Running the tools

From the repository root, reproduce the original row-index evaluation without
retraining:

```powershell
.\.venv\Scripts\python.exe src\evaluate_classifier.py `
  --model models\email_classifier.pkl `
  --data data\processed\emails.csv `
  --split original-test `
  --metrics-output reports\original_holdout\metrics.json `
  --misclassified-output reports\original_holdout\misclassified.csv
```

Analyze its mistakes:

```powershell
.\.venv\Scripts\python.exe src\inspect_errors.py `
  --model models\email_classifier.pkl `
  --data data\processed\emails.csv `
  --split original-test `
  --output-dir reports\original_holdout\error_analysis
```

For an independent manually reviewed dataset, omit `--split original-test` (the
default is to evaluate all supplied rows) and point `--data` at that CSV. Both
scripts have configurable input/output paths; run either with `--help` for all
options. Do not use `original-test` for a separate real-world CSV.

## Real-world evaluation format

`data/evaluation/real_world_template.csv` defines:

| Column | Meaning |
|---|---|
| `subject` | Message subject; may be blank |
| `body` | Message body used with subject as classifier text |
| `label` | Manually verified numeric target |
| `category` | Human-defined subtype such as newsletter, account_notification, spam, or phishing |
| `source` | Non-sensitive provenance such as manual_review or a test-corpus name |

Keep the existing meanings: `0` is legitimate; `1` is the model's merged malicious
class, including both spam and phishing. The binary value does not distinguish
annoying marketing, fraud, credential theft, malware delivery, or other threat
types. Verification should consider content, URLs, headers, expected user action,
and account context. A recognizable organization name or apparent sender is not by
itself evidence that a message is legitimate.

Do not commit private Gmail content, personal identifiers, access tokens, OAuth
files, session cookies, passwords, or authentication credentials. Use synthetic or
properly redacted examples in the repository, and keep any private evaluation CSV
outside version control.

## Recommended next work

1. Build a private, manually verified, time-recent test set with explicit categories
   for newsletters, transactional notifications, ordinary correspondence, spam,
   and phishing; evaluate it once as an independent benchmark.
2. Add stable record IDs, dataset/model hashes, package versions, split manifests,
   and corpus provenance to future artifacts so evaluation lineage is provable.
3. Use group-aware splitting for exact and near-duplicate message families, and
   consider source/time holdouts to measure generalization beyond corpus artifacts.
4. Manually review suspicious extreme-length and non-message records, near-duplicate
   families, and ambiguous labels before authorizing any later data changes.
5. Review probability calibration and decision-threshold tradeoffs on the real-world
   validation set. Do not tune a threshold on the final test set.
6. In a later, explicitly authorized modeling phase, reconsider whether the product
   needs separate spam and phishing outcomes; the current labels cannot provide that
   distinction.
