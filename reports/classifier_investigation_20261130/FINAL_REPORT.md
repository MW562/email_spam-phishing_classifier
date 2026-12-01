# Original versus synthetic classifier investigation

Investigation date: 2026-11-30

## Scope and artifact identity

No dataset or model was changed, retrained, or replaced. The diagnostic code loads
the frozen artifacts read-only and refuses to overwrite an existing output
directory.

There is an important provenance mismatch in the repository:

- `models/email_classifier.pkl` is the original classifier.
- `models/email_classifier_synthetic_250.pkl` is **not synthetic-only**. Its
  training record says it used 32,349 original training rows plus 250 synthetic
  legitimate rows, with 8,088 original rows held out.
- `src/train_synthetic.py` and `reports/synthetic_pilot_metrics.json` describe the
  1,000-row synthetic-only pilot that obtained 100% internal accuracy, but the
  script and report are untracked and its default model artifact,
  `models/email_classifier_synthetic.pkl`, is absent. No synthetic-only fitted
  classifier exists anywhere under the repository, including ignored files.

Consequently, a direct frozen-artifact evaluation of the claimed synthetic-only
classifier is impossible from this checkout. The like-for-like evaluation below
uses the original model and the only available synthetic-named model, the
original-plus-250 artifact. This result must not be relabeled as a synthetic-only
evaluation. Once the actual synthetic-only `.pkl` used by the Gmail application
is supplied, the same command can evaluate it without retraining.

The six Gmail confidences quoted in the investigation request do not match any
confidence (to four decimal places) produced for the 85-row evaluation set by any
of the three repository models. The Gmail application code is also absent from
this repository. That means the exact deployed artifact and exact input
representation cannot be verified here; the missing model or an application-side
subject/body/HTML transformation is the most likely explanation.

## Pipeline comparison

All pipelines use numeric labels `0 = legitimate` and `1 = malicious`, where the
positive class merges spam, phishing, and fraud.

| Setting | Original | Synthetic-only pilot script | Available synthetic-250 artifact |
|---|---|---|---|
| Training data | 80% stratified split of 40,437 public rows | 800 of 1,000 synthetic rows | Original training split + 250 synthetic legitimate rows |
| Test data | 20% row-random public holdout | 200 synthetic rows, grouped by template | Same 8,088-row original holdout |
| Text preprocessing | TF-IDF lowercasing and Unicode accent stripping | Same as original | HTML entity decode, NFKC normalization, removal of invisible `Cf` controls, whitespace collapse, lowercase and accent stripping in a custom preprocessor |
| TF-IDF | word unigrams/bigrams, `min_df=2`, `max_features=60000`, L2 norm | Same | Same feature settings; built-in lowercase/accent options disabled because the custom preprocessor performs them |
| Logistic regression | `C=1`, `lbfgs`, balanced weights, `max_iter=2000`, no fixed random seed | `C=1`, `lbfgs`, balanced weights, `max_iter=1000`, `random_state=42` | `C=1`, `lbfgs`, balanced weights, `max_iter=2000`, `random_state=42` |

The pilot uses `StratifiedGroupKFold` with `template_id`, preventing the exact same
template family from crossing its selected train/test fold. That is better than a
row-random synthetic split, but both sides still come from one synthetic
generation process and are not independent real-world data.

## Prediction/probability compatibility

For both available artifacts on all 85 real-world rows:

- `classes_` is `[0, 1]` in `predict_proba()` column order.
- `predict()` returns shape `(85,)`; `predict_proba()` returns `(85, 2)`.
- Every probability row sums to one.
- Every `predict()` result equals `classes_[argmax(predict_proba())]`.
- Outputs are binary integer predictions and floating-point probabilities.

The Gmail application should derive a malicious score using
`classes_.index(1)`, and display confidence using the probability column for the
predicted label. Hard-coding column 1 as the predicted-class confidence would be
wrong for legitimate predictions, even though column 1 is correctly the
malicious probability for these artifacts.

The synthetic-250 artifact requires `src.text_preprocessing` to remain importable
when unpickled. Its mean absolute malicious-probability change versus the original
is 2.98 percentage points on this set (maximum 9.42 points), but no decision
crosses the default 0.5 threshold.

## Independent real-world evaluation

The shared evaluation file is `data/evaluation/real_world.csv`, SHA-256
`fe895558c9c42c9201eee4812054a06e1f8d15594125eb3229f05b2b82caacfb`.
It contains 85 manually labeled Gmail messages: 48 legitimate and 37 malicious.
The training records state that it was excluded from training. It is small and
category-skewed, so it is a useful diagnostic rather than a definitive production
benchmark.

| Metric | Original | Original + 250 synthetic legitimate |
|---|---:|---:|
| Accuracy | 49.41% | 49.41% |
| Malicious precision | 46.15% | 46.15% |
| Malicious recall | 97.30% | 97.30% |
| Malicious F1 | 62.61% | 62.61% |
| False-positive rate | 87.50% | 87.50% |
| False-negative rate | 2.70% | 2.70% |
| Confusion matrix (`[[TN, FP], [FN, TP]]`) | `[[6, 42], [1, 36]]` | `[[6, 42], [1, 36]]` |

The artifacts agree on all 85 predicted labels. The dominant failure is not
phishing recall; it is severe over-flagging of modern legitimate commercial mail:

| Category | Rows | Errors for each available model |
|---|---:|---:|
| Legitimate promotions | 41 | 38 false positives (92.68% FPR) |
| Legitimate notifications | 5 | 4 false positives (80.00% FPR) |
| Legitimate newsletters | 2 | 0 false positives |
| Phishing | 23 | 0 false negatives |
| Spam | 14 | 1 false negative (7.14% FNR) |

The set contains no explicit extortion category, so the reported extortion miss
cannot be estimated by category from these 85 rows.

## Weighted-feature findings

The original model's strongest legitimate weights are dominated by historical
corpus markers: `enron`, `vince`, `2002`, `2001`, `louise`, `2000`, `attached`,
`713`, `ect`, `wrote`, and energy-company vocabulary. Its strongest malicious
weights include `your`, `you`, `account`, `money`, `here`, `email`, `our`, `2004`,
`2005`, `online`, `remove`, and `click here`.

The synthetic-250 artifact retains essentially the same highest-weighted
features. The added legitimate examples move relevant features toward legitimate,
especially `account`, `in your`, `billing`, `favorites`, `subscriber`, `activity`,
`account message`, `account security`, `order history`, `browse`, and
`collection`. Four of the 40 largest absolute coefficient changes are features
seen in the supplied synthetic corpus but not the original corpus. These shifts
are directionally sensible, but 250 variants are too few relative to 32,349
original training rows and did not change a real-world decision.

Full coefficients and corpus frequencies are in `top_weighted_features.csv` and
`largest_coefficient_changes.csv`.

## Synthetic template-artifact findings

The synthetic pilot has 1,000 unique messages, balanced 500/500, generated as 25
variants from each of 40 template families (20 families per label). A descriptive
unigram/bigram document-frequency analysis using the pilot TF-IDF tokenization
found:

- 1,494 retained features;
- 1,201 features (80.39%) with at least 95% of occurrences in one class;
- 1,093 features (73.16%) that are both at least 95% class-pure and at least 50%
  concentrated in one template family.

Examples include entire phrases repeated in exactly 25 variants of one template,
such as `account activity`, `account message`, `without authorization`,
`without permission`, `your scheduled`, and `usual account`. This is strong
evidence that the pilot is dominated by artificial generation/template signatures.
The group-aware split prevents exact template reuse, but the large volume of
class-pure synthetic language shared across a single generation design still
makes the 100% score unrepresentative. Because the fitted synthetic-only model is
missing, its actual coefficient weights cannot be inspected; the report identifies
features available for it to exploit, not proof of the exact weights it learned.

See `synthetic_template_indicators.csv` for the ranked indicators.

## Recommendations for the next training-data phase

1. Keep the current models frozen until the actual Gmail-deployed synthetic-only
   artifact is recovered and hashed. Record the model path/hash in the application
   at startup so future results are attributable.
2. Add substantial, privacy-safe, time-recent legitimate mail across promotions,
   account-security notices, receipts, shipping, billing, newsletters,
   notifications, workplace mail, and ordinary correspondence. Include multiple
   brands, layouts, lengths, HTML styles, and writing sources.
3. Add equally diverse real or carefully curated malicious examples for account
   phishing, extortion, business-email compromise, credential theft, fraud, and
   commercial spam. The six manual examples already show that a synthetic-only
   corpus can miss extortion and account phishing even while recognizing one spam
   example.
4. Do not create labels from disjoint template families or disjoint generators.
   Use the same brands, topics, tone, formatting patterns, and generation methods
   on both sides where plausible, followed by human review. Remove boilerplate
   that directly reveals a template ID.
5. Split by campaign/template/near-duplicate group, sender or brand, source, and
   time. Hold out entire generators and real-world sources. Keep the 85-message
   Gmail set sealed; build a separate validation set for data/threshold decisions
   and a larger untouched final test set.
6. Report per-category and per-source metrics in addition to aggregate scores.
   Require acceptable false-positive rates for promotions/security notifications
   and acceptable false-negative rates for each high-risk attack category.
7. Consider separate outcomes for legitimate, commercial spam, and phishing/fraud.
   The current merged positive label forces a single threshold to represent very
   different risks and makes legitimate marketing vocabulary look malicious.
8. After data coverage improves, evaluate calibration and threshold tradeoffs on
   a validation set. Do not tune on the final Gmail test set. Text-only modeling
   should eventually be complemented by URL, sender/domain-authentication, header,
   and attachment signals.

## Exact commands

Run the complete read-only comparison with a new timestamped report directory:

```powershell
$investigationStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$investigationDir = "reports\classifier_investigation_$investigationStamp"
.\.venv\Scripts\python.exe -m src.investigate_classifiers `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic_250.pkl `
  --data data\evaluation\real_world.csv `
  --original-training-data data\processed\emails.csv `
  --synthetic-training-data data\processed\synthetic_legitimate_250.csv `
  --template-data data\synthetic\synthetic_pilot.csv `
  --output-dir $investigationDir `
  --top-n 30
```

Evaluate the actual synthetic-only artifact after placing the exact frozen Gmail
model at `models\email_classifier_synthetic.pkl` (this command does not train it):

```powershell
$syntheticAuditStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$syntheticAuditDir = "reports\synthetic_only_investigation_$syntheticAuditStamp"
.\.venv\Scripts\python.exe -m src.investigate_classifiers `
  --baseline-model models\email_classifier.pkl `
  --candidate-model models\email_classifier_synthetic.pkl `
  --data data\evaluation\real_world.csv `
  --original-training-data data\processed\emails.csv `
  --synthetic-training-data data\synthetic\synthetic_pilot.csv `
  --template-data data\synthetic\synthetic_pilot.csv `
  --output-dir $syntheticAuditDir `
  --top-n 30
```

Run the repository tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The diagnostic intentionally fails if its output directory already exists. Use a
new timestamp rather than `--force`; neither command invokes a training script.
