from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from privte_pipeline.algorithms.privte_preprocessor_v32 import (  # noqa: E402
    PriVTEPreprocessorV32Extractor,
)
from privte_pipeline.algorithms.registry import build_extractor  # noqa: E402
from privte_pipeline.renderers import build_text_evidence  # noqa: E402
from privte_pipeline.schemas.preprocessor_v3 import build_v3_evidence  # noqa: E402


def frame(
    *,
    present: bool = True,
    black: bool = False,
    people: int = 1,
    partial: bool = False,
) -> dict:
    face_box = None
    if present:
        face_box = (
            {"x1": 0.0, "y1": 0.2, "x2": 0.1, "y2": 0.8}
            if partial
            else {"x1": 0.3, "y1": 0.2, "x2": 0.7, "y2": 0.8}
        )
    return {
        "face_visible": present,
        "face_mesh_visible": present,
        "face_count": people if present else 0,
        "person_count": people if present else 0,
        "hand_visible": False,
        "_face_box_internal": face_box,
        "_mean_luminance_internal": 4.0 if black else 80.0,
        "_luminance_std_internal": 2.0 if black else 25.0,
        "_dark_pixel_ratio_internal": 0.99 if black else 0.1,
        "_edge_density_internal": 0.001 if black else 0.08,
    }


def motion(global_value: float = 0.0, border_value: float = 0.0) -> dict:
    return {"global_motion": global_value, "border_motion": border_value}


def ledger_window(
    scene: str,
    *,
    allowed: bool = False,
    state: str = "scene_unobservable_empty",
    confidence: str = "low",
) -> dict:
    return {
        "window_order": 1,
        "relative_position": "early",
        "dominant_behavior_state": state,
        "component_states": {
            "device_context": "collection_screen_context_known",
            "screen_orientation": "screen_orientation_not_observable",
            "posture_state": "posture_not_reliably_estimable",
            "hand_device_evidence_strength": "none",
            "hand_device_spatial_support": "none",
            "interaction_rhythm": "scene_gated_no_operation_claim",
            "eye_fatigue_proxy": "not_estimable_no_facemesh",
            "motion_confounding": "none",
            "collection_screen_context": "front_camera_collection_device",
            "visible_external_device": "none",
            "face_camera_alignment": "none",
            "screen_orientation_basis": "face_mesh_camera_alignment",
            "foreground_hand_support": "none",
            "front_screen_tip_motion": "none",
            "hand_face_overlap": "none",
            "scene_status": scene,
            "subject_presence": "not_observed",
            "camera_stability": "stable_or_not_displaced",
            "behavior_analysis_allowed": "yes" if allowed else "no",
        },
        "quality_gates": {
            "face_visibility": "none",
            "hand_visibility": "none",
            "device_visibility": "none",
            "state_confidence": confidence,
        },
        "local_proxy_counts": {"facial_action_proxy_count": 0},
    }


class PriVTEV32SceneGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = PriVTEPreprocessorV32Extractor(
            {
                "scene_black_mean_luminance": 18.0,
                "scene_black_luminance_std": 12.0,
                "scene_black_edge_density": 0.01,
                "scene_black_dark_pixel_ratio": 0.9,
                "scene_black_window_ratio": 0.8,
                "scene_empty_presence_ratio": 0.1,
                "scene_empty_motion_threshold": 0.02,
                "scene_multi_person_window_ratio": 0.25,
                "scene_camera_border_motion_threshold": 0.08,
                "scene_camera_shift_pair_ratio": 0.5,
                "scene_temporary_absence_ratio": 0.25,
                "scene_leave_return_min_absent_frames": 2,
                "scene_partial_subject_ratio": 0.5,
            }
        )

    def test_black_requires_low_information_not_only_darkness(self) -> None:
        self.assertTrue(self.extractor._black_or_covered_frame(frame(black=True)))
        dark_structured = frame(black=True)
        dark_structured["_edge_density_internal"] = 0.08
        self.assertFalse(self.extractor._black_or_covered_frame(dark_structured))

    def test_black_window_hard_gates_behavior(self) -> None:
        result = self.extractor._scene_summary(
            [frame(present=False, black=True) for _ in range(10)],
            [motion() for _ in range(9)],
        )
        self.assertEqual(result["scene_status"], "black_or_lens_covered")
        self.assertFalse(result["behavior_analysis_allowed"])

    def test_empty_and_motion_uncertain_are_separate(self) -> None:
        empty = self.extractor._scene_summary(
            [frame(present=False) for _ in range(10)],
            [motion(0.0) for _ in range(9)],
        )
        uncertain = self.extractor._scene_summary(
            [frame(present=False) for _ in range(10)],
            [motion(0.04) for _ in range(9)],
        )
        self.assertEqual(empty["scene_status"], "empty_scene")
        self.assertEqual(uncertain["scene_status"], "subject_presence_uncertain")

    def test_leave_return_partial_multi_and_camera_shift(self) -> None:
        leave_return = self.extractor._scene_summary(
            [
                frame(),
                frame(),
                frame(present=False),
                frame(present=False),
                frame(),
                frame(),
            ],
            [motion() for _ in range(5)],
        )
        partial = self.extractor._scene_summary(
            [frame(partial=True) for _ in range(6)],
            [motion() for _ in range(5)],
        )
        multi = self.extractor._scene_summary(
            [frame(people=2) for _ in range(6)],
            [motion() for _ in range(5)],
        )
        displaced = self.extractor._scene_summary(
            [frame() for _ in range(6)],
            [motion(0.1, 0.12) for _ in range(5)],
        )
        self.assertEqual(
            leave_return["scene_status"], "participant_leave_and_return"
        )
        self.assertEqual(partial["scene_status"], "partial_or_off_camera")
        self.assertEqual(multi["scene_status"], "usable_with_multi_person_warning")
        self.assertTrue(multi["behavior_analysis_allowed"])
        self.assertEqual(
            displaced["scene_status"], "camera_or_lens_obstruction_change"
        )

    def test_transient_face_miss_does_not_make_partial_window(self) -> None:
        frames = [frame(), frame(), frame(), frame()]
        frames[1]["face_visible"] = False
        frames[1]["face_mesh_visible"] = False
        frames[1]["face_count"] = 0
        frames[1]["_face_box_internal"] = None
        result = self.extractor._scene_summary(
            frames,
            [motion() for _ in range(3)],
        )
        self.assertEqual(result["scene_status"], "usable_observation")

    def test_usable_scene_allows_behavior_analysis(self) -> None:
        result = self.extractor._scene_summary(
            [frame() for _ in range(10)],
            [motion(0.005, 0.004) for _ in range(9)],
        )
        self.assertEqual(result["scene_status"], "usable_observation")
        self.assertTrue(result["behavior_analysis_allowed"])

    def test_session_without_usable_windows_becomes_insufficient(self) -> None:
        counts = {"empty_scene": 1, "black_or_lens_covered": 1}
        self.assertEqual(
            self.extractor._session_scene_status(
                __import__("collections").Counter(counts), 2
            ),
            "no_usable_observation_windows",
        )

    def test_scene_gated_ledger_removes_behavior_claims(self) -> None:
        ledger = self.extractor._ordered_evidence_ledger(
            [ledger_window("empty_scene")]
        )
        names = {claim["name"] for claim in ledger[0]["claims"]}
        self.assertIn("scene_status", names)
        self.assertIn("subject_presence", names)
        self.assertNotIn("hand_screen_interaction_strength", names)
        self.assertNotIn("operation_rhythm", names)
        self.assertNotIn("screen_orientation", names)
        self.assertEqual(ledger[0]["evidence_role"], "quality_limitation")

        v3 = build_v3_evidence(
            sample_id="scene_gate_test",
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
            reliability_note=["Scene-gated observation."],
            internal_debug={
                "_mean_luminance_internal": 4.0,
                "_edge_density_internal": 0.001,
            },
        )
        rendered = build_text_evidence(
            {
                "sample_id": "scene_gate_test",
                "evidence": {"feature_blocks": {"v3_evidence": v3}},
            }
        )
        package = json.loads(rendered)
        self.assertNotIn("internal_debug", package)
        self.assertNotIn("_mean_luminance_internal", rendered)
        self.assertNotIn("_edge_density_internal", rendered)

    def test_scene_gated_windows_do_not_create_behavior_counterevidence(self) -> None:
        windows = [ledger_window("empty_scene")]
        ledger = self.extractor._ordered_evidence_ledger(windows)
        balance = self.extractor._v3_evidence_balance(
            windows=windows,
            ledger=ledger,
            transitions=[],
            episodes=[],
            component_summary={},
        )
        self.assertEqual(balance["counterevidence"], [])
        self.assertEqual(
            balance["quality_limitations"][0]["evidence_id"], "W01"
        )
        self.assertIn(
            "behavior_absence_cannot_be_interpreted",
            balance["quality_limitations"][0]["limitations"],
        )

    def test_multi_person_window_cannot_support_absence_counterevidence(self) -> None:
        window = ledger_window(
            "usable_with_multi_person_warning",
            allowed=True,
            state="no_relevant_device_behavior_observed",
            confidence="medium",
        )
        ledger = self.extractor._ordered_evidence_ledger([window])
        self.assertEqual(ledger[0]["evidence_role"], "weak_context")
        balance = self.extractor._v3_evidence_balance(
            windows=[window],
            ledger=ledger,
            transitions=[],
            episodes=[],
            component_summary={},
        )
        self.assertEqual(balance["counterevidence"], [])

    def test_usable_window_can_support_observable_counterevidence(self) -> None:
        window = ledger_window(
            "usable_observation",
            allowed=True,
            state="no_relevant_device_behavior_observed",
            confidence="medium",
        )
        ledger = self.extractor._ordered_evidence_ledger([window])
        balance = self.extractor._v3_evidence_balance(
            windows=[window],
            ledger=ledger,
            transitions=[],
            episodes=[],
            component_summary={},
        )
        self.assertTrue(balance["counterevidence"])
        self.assertEqual(
            balance["counterevidence"][0]["supporting_evidence_ids"], ["W01"]
        )

    def test_registry_builds_v32(self) -> None:
        extractor = build_extractor("privte_preprocessor_v32", {})
        self.assertIsInstance(extractor, PriVTEPreprocessorV32Extractor)

    def test_visual_resources_are_cached_and_closed_once(self) -> None:
        built = []
        closed = []
        resource = {"hands": None, "face_mesh": None}
        self.extractor._build_visual_resources = lambda _cv2: built.append(1) or resource
        self.extractor._close_visual_resources = lambda value: closed.append(value)
        first = self.extractor._visual_resources(object())
        second = self.extractor._visual_resources(object())
        self.assertIs(first, second)
        self.assertEqual(len(built), 1)
        self.extractor.close()
        self.assertEqual(closed, [resource])
        self.assertIsNone(self.extractor._cached_visual_resources)


if __name__ == "__main__":
    unittest.main()
