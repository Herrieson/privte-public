from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from experiments.llm.run_llm_baseline import (  # noqa: E402
    build_messages,
    evidence_ids_from_text,
    metric_report,
    parse_json_response,
    prediction_schema_errors,
)
from experiments.ordinal_metrics import (  # noqa: E402
    bootstrap_confidence_intervals,
    expected_ordinal_distance_to_votes,
    quadratic_weighted_kappa,
)
from privte_pipeline.algorithms.privte_preprocessor_v3 import (  # noqa: E402
    PriVTEPreprocessorV3Extractor,
)
from privte_pipeline.llm_package import build_llm_evidence_package  # noqa: E402
from privte_pipeline.renderers import build_text_evidence  # noqa: E402
from privte_pipeline.schemas.preprocessor_v3 import (  # noqa: E402
    build_v3_evidence,
    validate_v3_evidence,
)


def synthetic_window(
    *,
    order: int,
    stage: str,
    state: str,
    screen: str,
    posture: str,
    hand_strength: str,
    rhythm: str,
) -> dict:
    return {
        "window_order": order,
        "relative_position": stage,
        "dominant_behavior_state": state,
        "component_states": {
            "device_context": "stable_device_context",
            "screen_orientation": screen,
            "posture_state": posture,
            "hand_device_evidence_strength": hand_strength,
            "hand_device_spatial_support": hand_strength,
            "hand_like_activity_near_device": hand_strength,
            "interaction_rhythm": rhythm,
            "eye_fatigue_proxy": "no_eye_fatigue_proxy_observed",
            "motion_confounding": "low",
            "multi_person_context": "single_person_context",
        },
        "quality_gates": {
            "face_visibility": "high",
            "hand_visibility": "high",
            "device_visibility": "high",
            "state_confidence": "high",
        },
        "local_proxy_counts": {"facial_action_proxy_count": 0},
    }


class CompositionalV3Test(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = PriVTEPreprocessorV3Extractor({})
        self.windows = [
            synthetic_window(
                order=1,
                stage="early",
                state="confirmed_repetitive_interaction_proxy",
                screen="sustained_screen_orientation_proxy",
                posture="close_to_screen_proxy",
                hand_strength="strong",
                rhythm="sustained_repetitive_interaction_proxy",
            ),
            synthetic_window(
                order=2,
                stage="middle",
                state="device_visible_no_confirmed_engagement",
                screen="screen_orientation_not_reliably_estimable",
                posture="visible_not_close_proxy",
                hand_strength="none",
                rhythm="no_repetitive_interaction_proxy",
            ),
            synthetic_window(
                order=3,
                stage="late",
                state="confirmed_interaction_proxy",
                screen="sustained_screen_orientation_proxy",
                posture="close_to_screen_proxy",
                hand_strength="strong",
                rhythm="isolated_interaction_proxy",
            ),
        ]

    def test_ordered_ledger_and_transition_ids(self) -> None:
        ledger = self.extractor._ordered_evidence_ledger(self.windows)
        transitions = self.extractor._transition_candidates(
            windows=self.windows,
            ledger=ledger,
            limit=6,
        )
        self.assertEqual(
            [item["evidence_id"] for item in ledger],
            ["W01", "W02", "W03"],
        )
        transition_types = {item["transition_type"] for item in transitions}
        self.assertIn("operation_pause_then_resume", transition_types)
        self.assertTrue(
            all(item["evidence_id"].startswith("T") for item in transitions)
        )
        self.assertNotIn("window_order", json.dumps(ledger))

    def test_empty_canonical_ledger_is_insufficient_not_counterevidence(self) -> None:
        v3 = self.extractor._build_v3_evidence(
            sample_id="evidence_empty",
            preprocessor={
                "session_metadata": {"analyzed_window_count": 1},
                "global_features": {
                    "stateful_behavior_summary": {"per_window_states": []}
                },
                "quality_summary": {
                    "overall_data_sufficiency": "adequate_for_frame_proxy_analysis",
                    "face_observability": "none",
                    "hand_observability": "none",
                    "device_observability": "none",
                },
                "event_windows": [],
            },
            video={},
        )
        self.assertEqual(v3["ordered_evidence_ledger"], [])
        self.assertEqual(
            v3["observation_scope"]["quality_overall"],
            "insufficient_observable_video_evidence",
        )
        self.assertEqual(v3["evidence_balance"]["counterevidence"], [])
        self.assertEqual(v3["episode_summary"], [])
        self.assertIn(
            "no_canonical_observable_video_window",
            v3["evidence_balance"]["quality_limitations"][0]["limitations"],
        )

    def test_schema_renderer_and_internal_debug_boundary(self) -> None:
        ledger = self.extractor._ordered_evidence_ledger(self.windows)
        transitions = self.extractor._transition_candidates(
            windows=self.windows,
            ledger=ledger,
            limit=6,
        )
        episode = {
            "evidence_id": "E01",
            "episode_type": "repeated_operation_episode",
            "strength": "strong",
            "stage": "early",
            "supporting_evidence_ids": ["W01"],
            "evidence": "repeated operation was observed",
            "quality": "usable",
        }
        v3 = build_v3_evidence(
            sample_id="evidence_test",
            observation_scope={"input_modality": "privacy_filtered_video_text_only"},
            global_summary={"dominant_observed_pattern": "test pattern"},
            component_summary={},
            ordered_evidence_ledger=ledger,
            transition_candidates=transitions,
            behavior_timeline=["Early: repeated operation was observed."],
            episode_summary=[episode],
            evidence_balance={
                "positive_evidence": [],
                "counterevidence": [],
                "quality_limitations": [],
            },
            reliability_note=["No raw media is included."],
            internal_debug={"secret_internal_field": "must_not_render"},
        )
        self.assertEqual(validate_v3_evidence(v3), [])
        record = {
            "sample_id": "evidence_test",
            "evidence": {"feature_blocks": {"v3_evidence": v3}},
        }
        rendered = build_text_evidence(record)
        package = json.loads(rendered)
        self.assertIn("ordered_evidence_ledger", package)
        self.assertEqual(
            package["evidence_contract"]["canonical_fact_layer"],
            "ordered_evidence_ledger",
        )
        self.assertNotIn("global_summary", package)
        self.assertNotIn("behavior_timeline", package)
        self.assertNotIn("internal_debug", package)
        self.assertNotIn("secret_internal_field", rendered)
        llm_package = build_llm_evidence_package(
            "evidence_test",
            {"feature_blocks": {"v3_evidence": v3}},
        )
        self.assertIn("ordered_evidence_ledger", llm_package)
        self.assertNotIn("global_summary", llm_package)
        self.assertNotIn("behavior_timeline", llm_package)
        self.assertNotIn("internal_debug", llm_package)
        self.assertNotIn("event_windows", llm_package)
        expected_ids = {"W01", "W02", "W03", "E01"} | {
            item["evidence_id"] for item in transitions
        }
        self.assertEqual(evidence_ids_from_text(rendered), expected_ids)

        first_claim = package["ordered_evidence_ledger"][0]["claims"][0]
        self.assertEqual(set(first_claim), {"name", "value"})
        self.assertNotIn("claim_level", first_claim)
        self.assertNotIn("typed_claims", package["ordered_evidence_ledger"][0])

    def test_prediction_grounding_validation(self) -> None:
        prediction = {
            "evidence_sufficiency": {
                "status": "usable_with_limitations",
                "supporting_evidence_ids": ["W01"],
                "limitations": [],
            },
            "observed_patterns": [
                {
                    "pattern": "repeated operation",
                    "strength": "medium",
                    "supporting_evidence_ids": ["E01"],
                }
            ],
            "risk_level": "mild_risk",
            "confidence": "medium",
            "evidence_used": ["W01", "E01"],
            "counterevidence_used": [],
            "confidence_modifiers": [],
            "missing_information": [],
            "needs_human_review": True,
            "policy_check": {
                "diagnostic_claim_made": False,
                "unsupported_identity_emotion_or_speech_inference": False,
            },
        }
        self.assertEqual(
            prediction_schema_errors(
                prediction,
                allowed_evidence_ids={"W01", "E01"},
            ),
            [],
        )
        prediction["evidence_used"] = ["W99"]
        errors = prediction_schema_errors(
            prediction,
            allowed_evidence_ids={"W01", "E01"},
        )
        self.assertIn("unsupported_evidence_ids:W99", errors)

    def test_prediction_schema_validation_handles_list_enums(self) -> None:
        prediction = {
            "evidence_sufficiency": {
                "status": ["usable_with_limitations"],
                "supporting_evidence_ids": ["W01"],
                "limitations": [],
            },
            "observed_patterns": [],
            "risk_level": "no_observed_risk",
            "confidence": ["low"],
            "evidence_used": ["W01"],
            "counterevidence_used": [],
            "confidence_modifiers": [],
            "missing_information": [],
            "needs_human_review": True,
            "policy_check": {
                "diagnostic_claim_made": False,
                "unsupported_identity_emotion_or_speech_inference": False,
            },
        }

        errors = prediction_schema_errors(
            prediction,
            allowed_evidence_ids={"W01"},
        )

        self.assertIn("invalid_confidence", errors)
        self.assertIn("invalid_evidence_sufficiency", errors)

    def test_response_parser_normalizes_singleton_enum_arrays(self) -> None:
        response = {
            "evidence_sufficiency": {
                "status": ["usable_with_limitations"],
                "supporting_evidence_ids": ["W01"],
                "limitations": [],
            },
            "observed_patterns": [
                {
                    "pattern": "passive viewing",
                    "strength": ["weak"],
                    "supporting_evidence_ids": ["W01"],
                }
            ],
            "risk_level": ["no_observed_risk"],
            "confidence": ["low"],
            "evidence_used": ["W01"],
            "counterevidence_used": [],
            "confidence_modifiers": [],
            "missing_information": [],
            "needs_human_review": True,
            "policy_check": {
                "diagnostic_claim_made": False,
                "unsupported_identity_emotion_or_speech_inference": False,
            },
        }

        parsed, error = parse_json_response(json.dumps(response))

        self.assertIsNone(error)
        self.assertEqual(parsed["risk_level"], "no_observed_risk")
        self.assertEqual(parsed["confidence"], "low")
        self.assertEqual(
            parsed["evidence_sufficiency"]["status"],
            "usable_with_limitations",
        )
        self.assertEqual(parsed["observed_patterns"][0]["strength"], "weak")

    def test_few_shot_messages_and_invalid_primary_denominator(self) -> None:
        text_evidence = json.dumps(
            {
                "ordered_evidence_ledger": [{"evidence_id": "W01"}],
                "transition_candidates": [],
                "episode_summary": [],
            }
        )
        response = {
            "evidence_sufficiency": {
                "status": "sufficient",
                "supporting_evidence_ids": ["W01"],
                "limitations": [],
            },
            "observed_patterns": [],
            "risk_level": "no_observed_risk",
            "confidence": "medium",
            "evidence_used": ["W01"],
            "counterevidence_used": [],
            "confidence_modifiers": [],
            "missing_information": [],
            "needs_human_review": False,
            "policy_check": {
                "diagnostic_claim_made": False,
                "unsupported_identity_emotion_or_speech_inference": False,
            },
        }
        messages = build_messages(
            {"text_evidence": text_evidence},
            [{"text_evidence": text_evidence, "response": response}],
        )
        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertNotIn("target_label", messages[-1]["content"])

        report = metric_report(
            [
                {
                    "sample_id": "a",
                    "target_label": "no_observed_risk",
                    "prediction": response,
                    "error": None,
                },
                {
                    "sample_id": "b",
                    "target_label": "no_observed_risk",
                    "prediction": None,
                    "error": "invalid",
                },
            ]
        )
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["accuracy_valid_predictions_only"], 1.0)
        self.assertEqual(report["per_label"]["no_observed_risk"]["support"], 2)

    def test_shared_ordinal_and_uncertain_label_metrics(self) -> None:
        perfect = quadratic_weighted_kappa(
            [
                ("no_observed_risk", "no_observed_risk"),
                ("mild_risk", "mild_risk"),
                ("moderate_risk", "moderate_risk"),
                ("high_risk", "high_risk"),
            ]
        )
        self.assertEqual(perfect["quadratic_weighted_kappa"], 1.0)
        distance = expected_ordinal_distance_to_votes(
            [
                (
                    "moderate_risk",
                    {"mild_risk": 2, "moderate_risk": 3},
                )
            ]
        )
        self.assertEqual(distance["mean_expected_ordinal_distance"], 0.4)
        interval = bootstrap_confidence_intervals(
            [1, 1, 1],
            lambda values: {"mean": sum(values) / len(values)},
            metric_names=["mean"],
            iterations=50,
            seed="test",
        )
        self.assertEqual(interval["intervals"]["mean"], {"lower": 1.0, "upper": 1.0})


if __name__ == "__main__":
    unittest.main()
