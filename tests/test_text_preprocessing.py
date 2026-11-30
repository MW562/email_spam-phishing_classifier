import unittest

from src.text_preprocessing import near_duplicate_key, normalize_email_text, preprocess_for_tfidf


class TextPreprocessingTests(unittest.TestCase):
    def test_decodes_entities_and_collapses_whitespace(self):
        self.assertEqual(
            normalize_email_text("  Save&nbsp;&amp;\n\tmorenow  "),
            "Save & morenow",
        )

    def test_removes_invisible_format_characters(self):
        self.assertEqual(normalize_email_text("cl\u200bick he\ufeffre"), "click here")

    def test_tfidf_preprocessor_preserves_baseline_case_and_accent_behavior(self):
        self.assertEqual(preprocess_for_tfidf("CAFÉ"), "cafe")

    def test_near_duplicate_key_ignores_case_spacing_and_punctuation(self):
        self.assertEqual(
            near_duplicate_key("Hello, WORLD!"),
            near_duplicate_key(" hello world "),
        )


if __name__ == "__main__":
    unittest.main()
