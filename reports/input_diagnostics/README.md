# Email input representation diagnostic

This report compares text representations against the same frozen classifier.
It is diagnostic only and does not authorize preprocessing or model deployment.
No email bodies, addresses, subjects, or extracted text are stored in these reports.

## Overall results

| Representation | Accuracy | Precision | Recall | F1 | FP | FN | FPR | FNR | Changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original subject + original body | 49.41% | 46.15% | 97.30% | 62.61% | 42 | 1 | 87.50% | 2.70% | 0 |
| Original subject only | 55.29% | 49.30% | 94.59% | 64.81% | 36 | 2 | 75.00% | 5.41% | 17 |
| Original body only | 49.41% | 46.15% | 97.30% | 62.61% | 42 | 1 | 87.50% | 2.70% | 0 |
| Original subject + HTML-cleaned body | 49.41% | 46.15% | 97.30% | 62.61% | 42 | 1 | 87.50% | 2.70% | 0 |
| Original subject + first 500 body characters | 49.41% | 46.15% | 97.30% | 62.61% | 42 | 1 | 87.50% | 2.70% | 8 |
| Original subject + first 1,500 body characters | 47.06% | 45.00% | 97.30% | 61.54% | 44 | 1 | 91.67% | 2.70% | 6 |

## Diagnostic findings

- Highest accuracy: `subject_only`.
- Lowest false-positive rate: `subject_only`.
- Highest malicious recall: `baseline`.
- Improvements can reflect information loss as well as useful cleanup. Review false negatives and per-category results before considering any production change.
- The cleaned-body representation removes markup/script/style boilerplate but deliberately preserves visible security wording and URL destinations.

Detailed overall and per-category metrics are in `summary.json`. Row-level prediction/probability changes and text lengths are in `predictions.csv`.
Neither file contains message content.
