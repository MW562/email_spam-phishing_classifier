import unittest

import numpy as np
import pandas as pd

from src.diagnose_email_inputs import (
    calculate_metrics,
    clean_html_body,
    combine_subject_body,
    predict_with_malicious_probability,
)


class ReversedClassModel:
    classes_ = np.array([1, 0])

    def predict(self, texts):
        return np.array([1, 0])

    def predict_proba(self, texts):
        return np.array([[0.8, 0.2], [0.1, 0.9]])


class EmailInputDiagnosticTests(unittest.TestCase):
    def test_html_cleaning_removes_markup_code_and_preserves_visible_security_text(self):
        source = """
            <html><head><style>.hidden {display:none}</style></head>
            <body><h1>Account&nbsp;warning</h1>
            <script>stealCookie()</script>
            <p>Verify your login <a href="https://example.test/verify?user=1">now</a>.</p>
            </body></html>
        """
        cleaned = clean_html_body(source)
        self.assertIn("Account warning", cleaned)
        self.assertIn("Verify your login", cleaned)
        self.assertIn("https://example.test/verify?user=1", cleaned)
        self.assertNotIn("display:none", cleaned)
        self.assertNotIn("stealCookie", cleaned)
        self.assertNotIn("<h1>", cleaned)

    def test_text_combination_matches_existing_format(self):
        subject = pd.Series([" Subject ", None, "Only subject"])
        body = pd.Series(["Body", "Only body", None])
        combined = combine_subject_body(subject, body)
        self.assertEqual(combined.tolist(), ["Subject \n\nBody", "Only body", "Only subject"])

    def test_malicious_probability_uses_actual_model_class_order(self):
        predictions, probabilities = predict_with_malicious_probability(
            ReversedClassModel(), ["one", "two"]
        )
        self.assertEqual(predictions.tolist(), [1, 0])
        self.assertEqual(probabilities.tolist(), [0.8, 0.1])

    def test_evaluation_calculations(self):
        metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision_malicious"], 0.5)
        self.assertEqual(metrics["recall_malicious"], 0.5)
        self.assertEqual(metrics["f1_malicious"], 0.5)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["false_positive_rate"], 0.5)
        self.assertEqual(metrics["false_negative_rate"], 0.5)
        self.assertEqual(metrics["confusion_matrix"]["values"], [[1, 1], [1, 1]])


if __name__ == "__main__":
    unittest.main()
