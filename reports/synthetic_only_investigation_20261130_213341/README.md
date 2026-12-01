# Frozen-classifier real-world investigation

No classifier was trained or modified by this diagnostic.

## Independent real-world results

| Metric | Original | Candidate |
|---|---:|---:|
| Accuracy | 49.4118% | 56.4706% |
| Malicious precision | 46.1538% | 0.0000% |
| Malicious recall | 97.2973% | 0.0000% |
| Malicious F1 | 62.6087% | 0.0000% |
| False-positive rate | 87.5000% | 0.0000% |
| False-negative rate | 2.7027% | 100.0000% |

Original confusion matrix `[TN, FP; FN, TP]`: `[[6, 42], [1, 36]]`

Candidate confusion matrix `[TN, FP; FN, TP]`: `[[48, 0], [37, 0]]`

See `diagnostics.json` for configuration, compatibility checks, provenance, category breakdowns, and deltas. See the CSV files for weighted features and synthetic-template indicators.
