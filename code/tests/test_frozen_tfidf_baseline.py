from __future__ import annotations

import unittest

from experiments.text.run_frozen_tfidf_baseline import (
    TfidfEncoder,
    public_text,
)


class FrozenTfidfBaselineTest(unittest.TestCase):
    def test_public_text_removes_linking_identifiers(self) -> None:
        text = public_text(
            {
                "sample_id": "evidence_secret_person",
                "ordered_evidence_ledger": [
                    {"evidence_id": "W01", "stage": "early"}
                ],
            }
        )
        self.assertNotIn("secret_person", text)
        self.assertIn("early", text)

    def test_vocabulary_is_fitted_only_from_supplied_training_texts(self) -> None:
        encoder = TfidfEncoder(
            maximum_features=100,
            minimum_document_frequency=1,
        ).fit(["train token"])
        self.assertIn("train", encoder.vocabulary)
        self.assertNotIn("validation_only", encoder.vocabulary)
        matrix = encoder.transform(["validation_only token"])
        self.assertEqual(matrix.shape[1], len(encoder.vocabulary))


if __name__ == "__main__":
    unittest.main()
