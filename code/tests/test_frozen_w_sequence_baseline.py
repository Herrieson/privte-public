from __future__ import annotations

import unittest

import numpy as np

from experiments.sequence.run_frozen_w_sequence_baseline import PositionalWEncoder


def window(stage: str, value: str) -> dict:
    return {
        "stage": stage,
        "evidence_role": "weak_context",
        "observability": "usable",
        "confidence": "medium",
        "claims": [{"name": "operation_rhythm", "value": value}],
        "limitations": [],
    }


class FrozenWSequenceBaselineTest(unittest.TestCase):
    def test_shuffling_windows_changes_positional_encoding(self) -> None:
        ledger = [window("early", "repeated_operation"), window("late", "not_observed")]
        encoder = PositionalWEncoder().fit([ledger])
        original = encoder.transform([ledger])
        shuffled = encoder.transform([[ledger[1], ledger[0]]])
        self.assertFalse(np.array_equal(original, shuffled))

    def test_unseen_positional_claim_does_not_expand_frozen_vocabulary(self) -> None:
        train = [[window("early", "not_observed")]]
        encoder = PositionalWEncoder().fit(train)
        before = len(encoder.vocabulary)
        matrix = encoder.transform([[window("early", "validation_only")]])
        self.assertEqual(len(encoder.vocabulary), before)
        self.assertEqual(matrix.shape[1], before + 12)


if __name__ == "__main__":
    unittest.main()
