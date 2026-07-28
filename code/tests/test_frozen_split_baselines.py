from __future__ import annotations

import unittest

import numpy as np

from experiments.tabular.run_frozen_split_baselines import (
    FeatureEncoder,
    fit_boosted_stumps,
    fit_logistic,
    predict_boosted_stumps,
    predict_logistic,
)
from experiments.tabular.run_tabular_baseline import (
    Sample,
    extract_features,
    feature_names,
    predict_rule,
)


def sample(sample_id: str, label: str, value: float, category: str) -> Sample:
    return Sample(
        sample_id=sample_id,
        label=label,
        features={"total_valid_duration_minutes": value, "custom": category},
        risk_label_counts={label: 1},
    )


class FrozenSplitBaselineTest(unittest.TestCase):
    def test_encoder_maps_unseen_validation_category_to_other(self) -> None:
        encoder = FeatureEncoder(
            ["total_valid_duration_minutes", "custom"]
        ).fit([sample("a", "no_observed_risk", 1, "seen")])
        matrix = encoder.transform(
            [sample("b", "mild_risk", 2, "validation_only")]
        )
        self.assertEqual(matrix.shape, (1, 3))
        self.assertEqual(matrix[0, -1], 1.0)

    def test_models_learn_simple_ordered_signal(self) -> None:
        x = np.asarray(
            [[-3.0], [-2.5], [-1.0], [-0.5], [0.5], [1.0], [2.5], [3.0]]
        )
        y = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        logistic = fit_logistic(x, y, l2=0.001, class_weight=True, epochs=1200)
        self.assertGreaterEqual(int((predict_logistic(x, logistic) == y).sum()), 6)
        prior, stages = fit_boosted_stumps(
            x, y, rounds=60, learning_rate=0.15, min_leaf=1
        )
        boosted = predict_boosted_stumps(
            x, prior, stages, learning_rate=0.15
        )
        self.assertGreaterEqual(int((boosted == y).sum()), 6)

    def test_v32_scene_gate_features_are_available_to_tabular_baselines(self) -> None:
        record = {
            "evidence": {
                "feature_blocks": {
                    "preprocessor_evidence": {
                        "session_metadata": {},
                        "global_features": {},
                        "quality_summary": {
                            "session_scene_status": "mixed_usable_and_scene_gated_windows",
                            "scene_usable_window_count": 7,
                            "scene_gated_window_count": 5,
                            "scene_usable_observation_level": "medium",
                            "scene_status_counts": {
                                "usable_observation": 7,
                                "empty_scene": 5,
                            },
                        },
                        "event_windows": [],
                    }
                }
            }
        }
        features = extract_features(record)
        self.assertEqual(features["scene_usable_window_count"], 7)
        self.assertEqual(features["scene_gated_window_count"], 5)
        self.assertIn("empty_scene=5", features["scene_status_counts"])
        self.assertIn("session_scene_status", feature_names("extended"))
        quality_only = feature_names("quality_only")
        self.assertIn("scene_status_counts", quality_only)
        self.assertNotIn("confirmed_interaction_window_count", quality_only)

    def test_transparent_rule_abstains_when_v32_has_no_usable_scene(self) -> None:
        label, detail = predict_rule(
            {
                "total_valid_duration_minutes": 30,
                "analyzed_window_count": 12,
                "scene_usable_window_count": 0,
            }
        )
        self.assertEqual(label, "insufficient_evidence")
        self.assertEqual(detail["scene_usable_windows"], 0)


if __name__ == "__main__":
    unittest.main()
