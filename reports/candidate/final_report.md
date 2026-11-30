# PhishLab controlled classifier experiment

Experiment date: 2026-11-29  
Deployment decision: **retain the original model**

## Scope and guardrails

One candidate was trained. The original `models/email_classifier.pkl` was not
overwritten and retained SHA-256
`4c03d91e6d74021715076cf732da80e03e859c9af9daf8319942d83bc7cd30f0`
before and after training. The private 85-message Gmail diagnostic set was not
read during data preparation, fitting, preprocessing fitting, weighting, model
selection, threshold selection, or hyperparameter selection. It was evaluated
only after the candidate artifact had been frozen.

No Electron, Qwen, Gmail OAuth, or API-schema code is present in or was changed
by this classifier repository.

## Data and pipeline audit

`prepare_data.py` reads each raw CSV, detects subject/body/label columns, joins
subject and body, maps legitimate labels to 0 and spam/phishing labels to 1,
drops unrecognized/blank records, removes exact text duplicates, and records the
source. The resulting processed file contains 40,437 rows:

| Source | Legitimate | Malicious | Total |
|---|---:|---:|---:|
| Enron | 15,791 | 13,954 | 29,745 |
| SpamAssasin | 4,091 | 1,718 | 5,809 |
| Nazario | 0 | 1,564 | 1,564 |
| Nigerian_Fraud | 0 | 3,319 | 3,319 |
| **Total** | **19,882** | **20,555** | **40,437** |

The original trainer uses a row-level stratified 80/20 split with seed 42, word
unigrams/bigrams, a 60,000-feature cap, and balanced Logistic Regression. The
processed data has no missing text, blank normalized text, invalid labels, or
conflicting near-duplicate labels. It has 39,729 conservative near-duplicate
groups. Twelve messages are at most 20 normalized characters, 18 exceed 100,000
characters, and two exceed 1,000,000; these were identified but not removed or
relabeled without ground-truth review.

The original split permits near-duplicate leakage. For the candidate, the same
8,088 baseline test rows were retained so both artifacts could be compared on
identical rows, while 221 training rows related to those test rows were excluded.
The candidate trained on 32,128 rows. The content-free split manifest contains
row IDs, hashes, sources, labels, and assignments but no email bodies.

The available legitimate sources are historical Enron and SpamAssassin data.
No suitable independently labeled modern legitimate training corpus is present.
The only modern legitimate messages available are in the prohibited diagnostic
set, so none were used for training.

## Controlled change

The candidate preserves binary word TF-IDF + Logistic Regression. Its serialized
pipeline performs the same preprocessing at fit and inference time:

1. Decode HTML character references.
2. Apply Unicode NFKC normalization.
3. Remove Unicode `Cf` invisible formatting characters.
4. Collapse excessive whitespace and trim.
5. Lowercase and strip Unicode accents.

To reduce dominance by old corpus-specific features, sample weights give equal
total weight to each class and equal total weight to each source within its
class. No decision threshold was tuned; `predict()` retains Logistic Regression's
default threshold. All other TF-IDF settings match the baseline.

Full parameters, composition, package versions, hashes, and the seed are in
`training_record.json`. The candidate artifact is 2,845,124 bytes with SHA-256
`972c6305f8c21f851fcdf3126da3f444a87ef9b8b4b795de8316491d8dd9ba40`.

## Shared public holdout comparison

Rows are actual `[legitimate, malicious]`; columns are predicted in the same
order.

| Metric | Original | Candidate | Change |
|---|---:|---:|---:|
| Accuracy | 98.5163% | 97.8610% | -0.6553 pp |
| Malicious precision | 98.2354% | 98.3072% | +0.0717 pp |
| Malicious recall | 98.8567% | 97.4702% | -1.3865 pp |
| Malicious F1 | 98.5451% | 97.8869% | -0.6582 pp |
| False positives | 73 | 69 | -4 |
| False negatives | 47 | 104 | +57 |
| False-positive rate | 1.8356% | 1.7350% | -0.1006 pp |

Original confusion matrix: `[[3904, 73], [47, 4064]]`  
Candidate confusion matrix: `[[3908, 69], [104, 4007]]`

The weighting helped the SpamAssassin subset (false positives 18 to 5), but it
hurt Enron substantially (false positives 55 to 64; false negatives 30 to 89).
The small aggregate false-positive gain is not worth the recall regression.

## Frozen real-world diagnostic comparison

The 85 rows contain 48 legitimate and 37 malicious messages. Conservative
normalization found 85 distinct groups, no duplicate campaign groups, no overlap
with the training groups, and no blank records.

| Metric | Original | Candidate | Change |
|---|---:|---:|---:|
| Accuracy | 49.4118% | 49.4118% | 0.0000 pp |
| Malicious precision | 46.1538% | 45.9459% | -0.2079 pp |
| Malicious recall | 97.2973% | 91.8919% | -5.4054 pp |
| Malicious F1 | 62.6087% | 61.2613% | -1.3474 pp |
| False positives | 42 | 40 | -2 |
| False negatives | 1 | 3 | +2 |
| False-positive rate | 87.5000% | 83.3333% | -4.1667 pp |

Original confusion matrix: `[[6, 42], [1, 36]]`  
Candidate confusion matrix: `[[8, 40], [3, 34]]`

### Category results

| Category | Rows | Original correct | Candidate correct | Original errors | Candidate errors |
|---|---:|---:|---:|---:|---:|
| Legitimate promotions | 41 | 3 | 4 | 38 FP | 37 FP |
| Legitimate notifications | 5 | 1 | 2 | 4 FP | 3 FP |
| Legitimate newsletters | 2 | 2 | 2 | 0 FP | 0 FP |
| Phishing | 23 | 23 | 23 | 0 FN | 0 FN |
| Spam | 14 | 13 | 11 | 1 FN | 3 FN |

The candidate's two fewer false positives are not a meaningful solution to the
promotion problem, and spam recall falls from 92.86% to 78.57%. Phishing recall
on these 23 messages remains 100%, but that small count cannot establish safety.

## Compatibility check

In the pinned environment (Python 3.13.1, pandas 3.0.5, NumPy 2.5.2,
scikit-learn 1.9.0, joblib 1.6.0), `joblib.load()` succeeds, the artifact exposes
the same `predict` and `predict_proba` interface, its classes are `[0, 1]`, and a
smoke prediction returns a one-dimensional binary array plus a two-column
probability array. The API response schema therefore would not need to change.
Deployment would also need `src.text_preprocessing` importable when unpickling.

## Recommendation and remaining risks

Do not deploy the candidate. Retain the original artifact because the candidate
fails the required tradeoff: false positives improve only marginally while
malicious recall and false negatives regress materially on both evaluations.

The main unresolved issue is training-data coverage, not model framework. Modern
legitimate promotional email is almost absent from the independent training
sources, while historical spam and legitimate promotions share vocabulary and
layout. The binary target also merges spam and phishing, hiding their different
costs. Additional risks are the small and category-skewed Gmail sample, old and
source-confounded public corpora, questionable extreme-length records, possible
semantic duplicates not found by the conservative grouping rule, and the
baseline holdout's near-duplicate leakage. The comparable holdout also assumes
the baseline artifact was trained from the complementary rows of the exact
hashed processed CSV, because the original trainer did not save a manifest.

The next low-risk experiment should obtain independently labeled, privacy-safe,
modern legitimate promotions for training while keeping this Gmail set sealed
as a final diagnostic. Without that data, threshold or weighting changes mainly
trade false positives for missed spam rather than teaching the model what a
legitimate promotion looks like.
