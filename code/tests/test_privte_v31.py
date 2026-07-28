from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from privte_pipeline.algorithms.privte_preprocessor_v0 import (  # noqa: E402
    PriVTEPreprocessorV0Extractor,
)
from privte_pipeline.algorithms.privte_preprocessor_v31 import (  # noqa: E402
    PriVTEPreprocessorV31Extractor,
)
from privte_pipeline.algorithms.registry import build_extractor  # noqa: E402
from privte_pipeline.renderers import build_text_evidence  # noqa: E402
from privte_pipeline.schemas.preprocessor_v3 import (  # noqa: E402
    build_v3_evidence,
    validate_v3_evidence,
)


def _landmarks(*, nose_x: float = 0.5, eye_dy: float = 0.0):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(264)]
    points[33] = SimpleNamespace(x=0.3, y=0.4)
    points[263] = SimpleNamespace(x=0.7, y=0.4 + eye_dy)
    points[1] = SimpleNamespace(x=nose_x, y=0.5)
    return points


def _frame(
    tip_x: float,
    *,
    hand_x: float = 0.9,
    hand_y: float = 0.8,
    face_alignment: str = "frontal",
):
    return {
        "face_camera_alignment": face_alignment,
        "_hand_centers_internal": [{"x": hand_x, "y": hand_y}],
        "_index_tips_internal": [{"x": tip_x, "y": 0.8}],
        "_hand_box_area_ratios_internal": [0.03],
        "_hand_boxes_internal": [
            {
                "x1": hand_x - 0.08,
                "y1": hand_y - 0.08,
                "x2": hand_x + 0.08,
                "y2": hand_y + 0.08,
            }
        ],
        "_face_box_internal": {"x1": 0.3, "y1": 0.2, "x2": 0.7, "y2": 0.65},
        "yolo_device_visible": False,
        "rectangle_device_visible": False,
        "screen_like_visible": False,
    }


def _summary(**overrides):
    value = {
        "hand_visibility_level": "high",
        "temporal_support_level": "high",
        "v2_effective_motion_confounding_level": "low",
        "v2_local_motion_confidence": "high",
        "face_mesh_visibility_level": "high",
        "lighting_quality": "high",
        "blur_quality": "high",
    }
    value.update(overrides)
    return value


def _window_state() -> dict:
    return {
        "window_order": 1,
        "relative_position": "early",
        "duration_bin": "about_one_minute",
        "dominant_behavior_state": "confirmed_repetitive_interaction_proxy",
        "component_states": {
            "device_context": "stable_device_context",
            "screen_orientation": "sustained_screen_orientation_proxy",
            "posture_state": "visible_not_close_proxy",
            "hand_device_evidence_strength": "strong",
            "hand_device_spatial_support": "high",
            "interaction_rhythm": "repeated_local_bursts_near_device",
            "eye_fatigue_proxy": "no_eye_fatigue_proxy_observed",
            "motion_confounding": "low",
            "collection_screen_context": "front_camera_collection_device",
            "visible_external_device": "none",
            "face_camera_alignment": "high",
            "screen_orientation_basis": "face_mesh_camera_alignment",
            "foreground_hand_support": "high",
            "front_screen_tip_motion": "elevated",
            "hand_face_overlap": "none",
        },
        "quality_gates": {
            "face_visibility": "high",
            "hand_visibility": "high",
            "device_visibility": "high",
            "state_confidence": "high",
        },
        "local_proxy_counts": {"facial_action_proxy_count": 0},
    }


class PriVTEV31Test(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = PriVTEPreprocessorV31Extractor(
            {
                "front_camera_collection_screen_context": True,
                "front_screen_tip_motion_threshold": 0.018,
                "front_screen_repetition_min_bursts": 2,
                "front_screen_sustained_min_bursts": 4,
            }
        )

    def test_face_alignment_geometry_and_empty_metrics(self) -> None:
        frontal = PriVTEPreprocessorV0Extractor._face_camera_alignment(_landmarks())
        near = PriVTEPreprocessorV0Extractor._face_camera_alignment(
            _landmarks(nose_x=0.6)
        )
        away = PriVTEPreprocessorV0Extractor._face_camera_alignment(
            _landmarks(nose_x=0.75)
        )
        empty = PriVTEPreprocessorV0Extractor._empty_face_mesh_metrics("none")
        self.assertEqual(frontal["face_camera_alignment"], "frontal")
        self.assertEqual(near["face_camera_alignment"], "near_frontal")
        self.assertEqual(away["face_camera_alignment"], "oblique_or_away")
        self.assertIsNone(empty["face_box_internal"])

    def test_foreground_hand_and_face_overlap_rules(self) -> None:
        self.assertTrue(self.extractor._foreground_screen_hand({"x": 0.5, "y": 0.8}, 0.01))
        self.assertFalse(self.extractor._foreground_screen_hand({"x": 0.5, "y": 0.4}, 0.03))
        self.assertFalse(self.extractor._foreground_screen_hand({"x": 0.5, "y": 0.4}, 0.01))
        box = {"x1": 0.3, "y1": 0.2, "x2": 0.7, "y2": 0.65}
        self.assertTrue(self.extractor._point_in_expanded_box({"x": 0.5, "y": 0.5}, box, 0.08))
        self.assertFalse(self.extractor._point_in_expanded_box({"x": 0.9, "y": 0.8}, box, 0.08))
        self.assertTrue(
            self.extractor._box_intersects_expanded_box(
                {"x1": 0.68, "y1": 0.45, "x2": 0.82, "y2": 0.62},
                box,
                0.05,
            )
        )

    def test_repeated_tip_motion_can_be_strong(self) -> None:
        frames = [_frame(x) for x in (0.2, 0.23, 0.23, 0.26, 0.26)]
        result = self.extractor._calibrate_front_camera_summary(
            summary=_summary(),
            frame_metrics=frames,
            motion_metrics=[{"global_motion": 0.0}] * 4,
        )
        self.assertEqual(result["front_screen_tip_motion_burst_count"], 2)
        self.assertEqual(result["hand_device_evidence_strength"], "strong")
        self.assertEqual(result["visible_external_device_level"], "none")

    def test_global_motion_and_hand_face_overlap_suppress_claim(self) -> None:
        moving = [_frame(x) for x in (0.2, 0.23, 0.23, 0.26, 0.26)]
        confounded = self.extractor._calibrate_front_camera_summary(
            summary=_summary(v2_effective_motion_confounding_level="high"),
            frame_metrics=moving,
            motion_metrics=[{"global_motion": 0.1}] * 4,
        )
        self.assertEqual(confounded["hand_device_evidence_strength"], "none")

        face_hand = [
            _frame(x, hand_x=0.5, hand_y=0.45)
            for x in (0.2, 0.23, 0.23, 0.26, 0.26)
        ]
        overlap = self.extractor._calibrate_front_camera_summary(
            summary=_summary(),
            frame_metrics=face_hand,
            motion_metrics=[{"global_motion": 0.0}] * 4,
        )
        self.assertIn(overlap["hand_face_overlap_level"], {"high", "very_high"})
        self.assertNotIn(overlap["hand_device_evidence_strength"], {"strong", "medium"})

        partial_overlap_frames = [
            _frame(0.2),
            _frame(0.23),
            _frame(0.23, hand_x=0.5, hand_y=0.45),
            _frame(0.26, hand_x=0.5, hand_y=0.45),
            _frame(0.26, hand_x=0.5, hand_y=0.45),
        ]
        partial_overlap = self.extractor._calibrate_front_camera_summary(
            summary=_summary(),
            frame_metrics=partial_overlap_frames,
            motion_metrics=[{"global_motion": 0.0}] * 4,
        )
        self.assertEqual(partial_overlap["hand_face_overlap_level"], "medium")
        self.assertNotIn(
            partial_overlap["hand_device_evidence_strength"], {"strong", "medium"}
        )

        sparse_overlap_frames = [
            _frame(0.2),
            _frame(0.23),
            _frame(0.23, hand_x=0.5, hand_y=0.45),
            _frame(0.26),
            _frame(0.26),
        ]
        sparse_overlap = self.extractor._calibrate_front_camera_summary(
            summary=_summary(),
            frame_metrics=sparse_overlap_frames,
            motion_metrics=[{"global_motion": 0.0}] * 4,
        )
        self.assertEqual(sparse_overlap["hand_face_overlap_level"], "low")
        self.assertNotIn(
            sparse_overlap["hand_device_evidence_strength"], {"strong", "medium"}
        )

    def test_external_device_requires_detector_or_corroboration(self) -> None:
        rectangle_only = [_frame(0.2) for _ in range(4)]
        for frame in rectangle_only:
            frame["rectangle_device_visible"] = True
        self.assertEqual(self.extractor._external_device_level(rectangle_only), "none")

        corroborated = [_frame(0.2) for _ in range(4)]
        for frame in corroborated:
            frame["rectangle_device_visible"] = True
            frame["screen_like_visible"] = True
        self.assertEqual(self.extractor._external_device_level(corroborated), "none")

        detected = [_frame(0.2) for _ in range(4)]
        for frame in detected:
            frame["yolo_device_visible"] = True
        self.assertEqual(self.extractor._external_device_level(detected), "very_high")

    def test_protocol_context_does_not_raise_visual_observability(self) -> None:
        item = {
            "window_order": 1,
            "relative_position": "early",
            "duration_bin": "about_one_minute",
            "sampled_frame_count": 5,
            "collection_screen_context": "front_camera_collection_device",
            "collection_screen_context_level": "high",
            "visible_external_device_level": "none",
            "face_camera_alignment_level": "none",
            "face_visibility_level": "none",
            "foreground_hand_level": "none",
            "hand_visibility_level": "none",
            "device_visibility_level": "very_high",
            "face_mesh_visibility_level": "none",
            "lighting_quality": "high",
            "blur_quality": "high",
            "v2_effective_motion_confounding_level": "low",
        }
        state = self.extractor._window_state(item)
        self.assertEqual(state["quality_gates"]["device_visibility"], "none")
        self.assertEqual(state["quality_gates"]["collection_context_known"], "yes")
        self.assertEqual(
            state["component_states"]["observability"],
            "limited_no_observable_subject_context",
        )

    def test_v31_ledger_schema_sources_and_renderer_privacy(self) -> None:
        ledger = self.extractor._ordered_evidence_ledger([_window_state()])
        typed = ledger[0]["typed_claims"]
        self.assertIn(
            "collection_screen_context=front_camera_collection_device", typed
        )
        self.assertIn("visible_external_device=none", typed)
        self.assertNotIn("device_visibility=high", typed)
        claims = {claim["name"]: claim for claim in ledger[0]["claims"]}
        self.assertEqual(
            claims["collection_screen_context"]["source_components"],
            ["collection_protocol"],
        )
        self.assertIn(
            "index_tip_temporal_motion",
            claims["hand_screen_interaction_strength"]["source_components"],
        )

        v3 = build_v3_evidence(
            sample_id="v31_test",
            observation_scope={"input_modality": "privacy_filtered_video_text_only"},
            global_summary={},
            component_summary={},
            ordered_evidence_ledger=ledger,
            transition_candidates=[],
            behavior_timeline=[],
            episode_summary=[],
            evidence_balance={
                "positive_evidence": [],
                "counterevidence": [],
                "quality_limitations": [],
            },
            reliability_note=["V3.1 front-camera proxy evidence."],
            internal_debug={"_index_tips_internal": [{"x": 0.2, "y": 0.8}]},
        )
        self.assertEqual(validate_v3_evidence(v3), [])
        rendered = build_text_evidence(
            {"sample_id": "v31_test", "evidence": {"feature_blocks": {"v3_evidence": v3}}}
        )
        package = json.loads(rendered)
        self.assertNotIn("internal_debug", package)
        self.assertNotIn("_index_tips_internal", rendered)
        self.assertNotIn('"x": 0.2', rendered)

    def test_registry_builds_v31(self) -> None:
        extractor = build_extractor("privte_preprocessor_v31", {})
        self.assertIsInstance(extractor, PriVTEPreprocessorV31Extractor)


if __name__ == "__main__":
    unittest.main()
