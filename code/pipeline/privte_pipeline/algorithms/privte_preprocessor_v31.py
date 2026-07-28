"""PriVTE preprocessor V3.1 for front-camera tablet interaction evidence.

V3.1 keeps the privacy-filtered V3 ledger contract while aligning the visual
components with the actual collection geometry: videos are recorded by the
tablet's front camera, so the collection screen is usually outside the image.
The method therefore separates protocol-known collection-screen context from
visible external-device detection, estimates coarse face-to-camera alignment,
and derives hand-screen interaction from foreground hand geometry and local
tip motion rather than requiring a hallucinated tablet rectangle.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .privte_preprocessor_v2 import PriVTEPreprocessorV2Extractor
from .privte_preprocessor_v3 import PriVTEPreprocessorV3Extractor


VISIBLE = {"low", "medium", "high", "very_high"}
USABLE = {"medium", "high", "very_high"}


class PriVTEPreprocessorV31Extractor(PriVTEPreprocessorV3Extractor):
    """Front-camera-aware behavior evidence extractor."""

    name = "privte_preprocessor_v31"
    version = "v3.1"
    feature_schema_version = "privte_evidence_v3_1_front_camera_compositional_ledger"

    def _window_summary(
        self,
        *,
        window_order: int,
        relative_position: str,
        relative_time_period: str,
        duration_bin: str,
        frame_metrics: list[dict[str, Any]],
        motion_metrics: list[dict[str, Any]],
        temporal_sampling_mode: str = "sparse_coverage_frames",
    ) -> dict[str, Any]:
        summary = super()._window_summary(
            window_order=window_order,
            relative_position=relative_position,
            relative_time_period=relative_time_period,
            duration_bin=duration_bin,
            frame_metrics=frame_metrics,
            motion_metrics=motion_metrics,
            temporal_sampling_mode=temporal_sampling_mode,
        )
        return self._calibrate_front_camera_summary(
            summary=summary,
            frame_metrics=frame_metrics,
            motion_metrics=motion_metrics,
        )

    def _calibrate_front_camera_summary(
        self,
        *,
        summary: dict[str, Any],
        frame_metrics: list[dict[str, Any]],
        motion_metrics: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not frame_metrics:
            return summary
        frame_count = len(frame_metrics)
        collection_context = bool(
            self.config.get("front_camera_collection_screen_context", True)
        )

        alignment_counts = Counter(
            str(frame.get("face_camera_alignment", "not_computed"))
            for frame in frame_metrics
        )
        aligned_frames = (
            alignment_counts["frontal"] + alignment_counts["near_frontal"]
        )
        frontal_frames = alignment_counts["frontal"]
        alignment_level = self._ratio_bin(aligned_frames / max(frame_count, 1))
        frontal_level = self._ratio_bin(frontal_frames / max(frame_count, 1))

        foreground_hand_frames = 0
        face_overlapping_hand_frames = 0
        hand_scale_values: list[float] = []
        for frame in frame_metrics:
            centers = frame.get("_hand_centers_internal", [])
            areas = frame.get("_hand_box_area_ratios_internal", [])
            hand_boxes = frame.get("_hand_boxes_internal", [])
            face_box = frame.get("_face_box_internal")
            frame_foreground = False
            frame_face_overlap = False
            for index, center in enumerate(centers):
                area = float(areas[index]) if index < len(areas) else 0.0
                hand_scale_values.append(area)
                if self._foreground_screen_hand(center, area):
                    frame_foreground = True
                if face_box and self._point_in_expanded_box(center, face_box, 0.08):
                    frame_face_overlap = True
                if (
                    face_box
                    and index < len(hand_boxes)
                    and self._box_intersects_expanded_box(
                        hand_boxes[index], face_box, 0.05
                    )
                ):
                    frame_face_overlap = True
            foreground_hand_frames += int(frame_foreground)
            face_overlapping_hand_frames += int(frame_face_overlap)

        foreground_hand_level = self._ratio_bin(
            foreground_hand_frames / max(frame_count, 1)
        )
        face_overlap_level = self._ratio_bin(
            face_overlapping_hand_frames / max(frame_count, 1)
        )
        tip_motion = self._tip_motion_values(frame_metrics)
        global_motion = [
            float(item.get("global_motion", 0.0)) for item in motion_metrics
        ]
        stabilized_tip_motion = [
            max(value - global_value * 0.35, 0.0)
            for value, global_value in zip(tip_motion, global_motion, strict=False)
        ]
        tip_threshold = float(
            self.config.get("front_screen_tip_motion_threshold", 0.018)
        )
        tip_bursts = self._count_temporal_bursts(
            stabilized_tip_motion,
            tip_threshold,
        )
        tip_motion_level = self._motion_level(
            max(stabilized_tip_motion or [0.0]),
            tip_threshold,
        )
        temporal_support = str(summary.get("temporal_support_level", "none"))
        motion_confounded = str(
            summary.get("v2_effective_motion_confounding_level", "none")
        ) in {"elevated", "high"}
        hands_usable = str(summary.get("hand_visibility_level", "none")) in USABLE
        hands_partial = str(summary.get("hand_visibility_level", "none")) in VISIBLE
        foreground_usable = foreground_hand_level in USABLE
        foreground_partial = foreground_hand_level in VISIBLE
        face_overlap_concerning = face_overlap_level in VISIBLE
        multi_person_interference = bool(summary.get("multi_person_interference"))
        repeated_tip_motion = tip_bursts >= int(
            self.config.get("front_screen_repetition_min_bursts", 2)
        )
        sustained_tip_motion = tip_bursts >= int(
            self.config.get("front_screen_sustained_min_bursts", 4)
        )

        if (
            collection_context
            and hands_usable
            and foreground_usable
            and repeated_tip_motion
            and temporal_support in {"medium", "high"}
            and not motion_confounded
            and not face_overlap_concerning
            and not multi_person_interference
        ):
            strength = "strong"
            interaction_status = "detected"
        elif (
            collection_context
            and hands_partial
            and foreground_partial
            and tip_motion_level in {"elevated", "high"}
            and tip_bursts >= 1
            and not face_overlap_concerning
            and not multi_person_interference
            and str(summary.get("v2_local_motion_confidence", "none"))
            not in {"none", "confounded"}
        ):
            strength = "medium"
            interaction_status = "possible"
        elif collection_context and foreground_partial and tip_bursts >= 1:
            strength = "weak_context"
            interaction_status = "front_screen_motion_only"
        else:
            strength = "none"
            interaction_status = "not_observed"

        if strength in {"strong", "medium"} and sustained_tip_motion:
            rhythm = "sustained_repetitive_interaction_proxy"
        elif strength in {"strong", "medium"} and repeated_tip_motion:
            rhythm = "repeated_local_bursts_near_device"
        elif strength in {"strong", "medium"} and tip_bursts == 1:
            rhythm = "isolated_interaction_proxy"
        elif motion_confounded and tip_bursts >= 1:
            rhythm = "motion_confounded_device_region_activity"
        elif strength == "weak_context" and tip_bursts >= 2:
            rhythm = "device_region_repeated_motion_without_confirmed_hand"
        else:
            rhythm = "no_repetitive_interaction_proxy"

        orientation_usable = (
            collection_context
            and alignment_level in USABLE
            and str(summary.get("face_mesh_visibility_level", "none")) in USABLE
            and not motion_confounded
        )
        summary.update(
            {
                "collection_screen_context": (
                    "front_camera_collection_device"
                    if collection_context
                    else "not_declared"
                ),
                "collection_screen_context_level": (
                    "high" if collection_context else "none"
                ),
                "visible_external_device_level": self._external_device_level(
                    frame_metrics
                ),
                "visible_external_device_source": self._external_device_source(
                    frame_metrics
                ),
                "face_camera_alignment_level": alignment_level,
                "face_frontal_level": frontal_level,
                "face_camera_alignment_counts": dict(alignment_counts),
                "foreground_hand_level": foreground_hand_level,
                "hand_face_overlap_level": face_overlap_level,
                "front_screen_tip_motion_level": tip_motion_level,
                "front_screen_tip_motion_burst_count": tip_bursts,
                "front_screen_hand_scale_level": self._ratio_bin(
                    min(max(hand_scale_values or [0.0]) / 0.08, 1.0)
                ),
                "hand_device_evidence_strength": strength,
                "hand_device_spatial_relation_level": foreground_hand_level,
                "hand_device_overlap_level": foreground_hand_level,
                "hand_device_spatial_source": "front_camera_screen_interaction_zone",
                "device_interaction_status": interaction_status,
                "interaction_evidence_basis": (
                    "front_camera_foreground_hand_tip_motion_and_face_alignment"
                ),
                "hand_device_interaction_proxy": strength in {"strong", "medium"},
                "interaction_intensity": (
                    "high"
                    if strength == "strong"
                    else "elevated"
                    if strength == "medium"
                    else "low"
                    if strength == "weak_context"
                    else "none"
                ),
                "interaction_rhythm_v31": rhythm,
                "stable_screen_context": orientation_usable,
                "screen_gaze_proxy": orientation_usable,
                "screen_orientation_basis": "face_mesh_camera_alignment",
                "event_confidence": self._event_confidence_v31(
                    summary=summary,
                    strength=strength,
                    orientation_usable=orientation_usable,
                ),
            }
        )
        summary["local_motion_burst_count"] = tip_bursts
        summary["motion_pattern"] = self._motion_pattern(tip_motion_level, tip_bursts)
        return summary

    def _summarize_frame_analyses(
        self, analyses: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Recompute aggregate visibility using V3.1 observable components."""

        frame_summary = super()._summarize_frame_analyses(analyses)
        readable = [item for item in analyses if item.get("sampled_frame_count", 0) > 0]
        visual_context_windows = [
            item
            for item in readable
            if self._visual_context_observability(item) not in {"none", "not_computed"}
        ]
        external_device_windows = [
            item
            for item in readable
            if item.get("visible_external_device_level") not in {"none", "not_computed"}
        ]
        alignment_windows = [
            item
            for item in readable
            if item.get("face_camera_alignment_level") not in {"none", "not_computed"}
        ]
        foreground_hand_windows = [
            item
            for item in readable
            if item.get("foreground_hand_level") not in {"none", "not_computed"}
        ]
        denominator = max(len(readable), 1)
        quality = frame_summary["quality_summary"]
        quality["device_observability"] = self._ratio_bin(
            len(visual_context_windows) / denominator
        )
        quality["visual_context_observability"] = quality["device_observability"]
        quality["external_device_observability"] = self._ratio_bin(
            len(external_device_windows) / denominator
        )
        quality["face_camera_alignment_observability"] = self._ratio_bin(
            len(alignment_windows) / denominator
        )
        quality["foreground_hand_observability"] = self._ratio_bin(
            len(foreground_hand_windows) / denominator
        )
        quality["collection_screen_context"] = (
            "protocol_known"
            if self.config.get("front_camera_collection_screen_context", True)
            else "not_declared"
        )

        global_features = frame_summary["global_features"]
        global_features["device_visibility_level"] = quality["device_observability"]
        global_features["visible_external_device_level"] = quality[
            "external_device_observability"
        ]
        global_features["face_camera_alignment_level"] = quality[
            "face_camera_alignment_observability"
        ]
        global_features["foreground_hand_level"] = quality[
            "foreground_hand_observability"
        ]
        frame_summary["status"] = "preprocessor_v31_front_camera_behavior_analysis"
        frame_summary["limitations"] = [
            "front_camera_screen_context_is_protocol_known_not_visually_detected",
            "face_camera_alignment_is_a_coarse_screen_orientation_proxy_not_gaze_tracking",
            "hand_screen_interaction_is_an_indirect_foreground_hand_motion_proxy",
            "visible_external_devices_require_object_or_multi_cue_support",
            "touch_coordinates_and_screen_content_are_not_observed",
            "relative_window_order_only",
        ]
        frame_summary["missing_information"] = [
            "validated_eye_tracking",
            "confirmed_touch_coordinates",
            "validated_device_touch_logs",
            "screen_content",
        ]
        analysis = frame_summary["frame_analysis_summary"]
        analysis["visual_context_window_count"] = len(visual_context_windows)
        analysis["visible_external_device_window_count"] = len(
            external_device_windows
        )
        analysis["face_camera_alignment_window_count"] = len(alignment_windows)
        analysis["foreground_hand_window_count"] = len(foreground_hand_windows)
        return frame_summary

    def _foreground_screen_hand(self, center: dict[str, Any], area: float) -> bool:
        x = float(center.get("x", 0.5))
        y = float(center.get("y", 0.5))
        lower_y = float(self.config.get("front_screen_lower_zone_y", 0.62))
        edge_x = float(self.config.get("front_screen_edge_zone_x", 0.1))
        edge_min_y = float(self.config.get("front_screen_edge_zone_min_y", 0.45))
        # A hand is screen-proximal only when it enters from the lower image or
        # a lower side edge. Hand scale alone is deliberately insufficient:
        # a large hand near the face is a common false positive in front-camera
        # recordings. ``area`` remains accepted for API compatibility and
        # audit tests, but is not an independent trigger.
        _ = area
        return bool(
            y >= lower_y
            or ((x <= edge_x or x >= 1.0 - edge_x) and y >= edge_min_y)
        )

    @staticmethod
    def _point_in_expanded_box(
        point: dict[str, Any], box: dict[str, Any], margin: float
    ) -> bool:
        return (
            float(box["x1"]) - margin
            <= float(point.get("x", -1.0))
            <= float(box["x2"]) + margin
            and float(box["y1"]) - margin
            <= float(point.get("y", -1.0))
            <= float(box["y2"]) + margin
        )

    @staticmethod
    def _box_intersects_expanded_box(
        first: dict[str, Any], second: dict[str, Any], margin: float
    ) -> bool:
        expanded = {
            "x1": max(0.0, float(second["x1"]) - margin),
            "y1": max(0.0, float(second["y1"]) - margin),
            "x2": min(1.0, float(second["x2"]) + margin),
            "y2": min(1.0, float(second["y2"]) + margin),
        }
        return PriVTEPreprocessorV2Extractor._boxes_overlap(first, expanded)

    @staticmethod
    def _tip_motion_values(frame_metrics: list[dict[str, Any]]) -> list[float]:
        values = []
        for previous, current in zip(frame_metrics, frame_metrics[1:], strict=False):
            left = previous.get("_index_tips_internal", [])
            right = current.get("_index_tips_internal", [])
            if not left or not right:
                values.append(0.0)
                continue
            best = min(
                math.sqrt(
                    (float(a["x"]) - float(b["x"])) ** 2
                    + (float(a["y"]) - float(b["y"])) ** 2
                )
                for a in left
                for b in right
            )
            values.append(best)
        return values

    @staticmethod
    def _external_device_level(frame_metrics: list[dict[str, Any]]) -> str:
        # Geometric rectangles are useful as internal corroboration but are not
        # specific enough to establish an external device in classrooms.
        object_only = sum(bool(frame.get("yolo_device_visible")) for frame in frame_metrics)
        ratio = object_only / max(len(frame_metrics), 1)
        return PriVTEPreprocessorV2Extractor._ratio_bin(ratio)

    @staticmethod
    def _external_device_source(frame_metrics: list[dict[str, Any]]) -> str:
        object_frames = sum(
            bool(frame.get("yolo_device_visible")) for frame in frame_metrics
        )
        corroborated = sum(
            sum(
                bool(frame.get(field))
                for field in (
                    "yolo_device_visible",
                    "rectangle_device_visible",
                    "screen_like_visible",
                )
            )
            >= 2
            for frame in frame_metrics
        )
        if object_frames and corroborated:
            return "object_detector_and_geometric_corroboration"
        if object_frames:
            return "object_detector"
        return "none"

    @staticmethod
    def _event_confidence_v31(
        *, summary: dict[str, Any], strength: str, orientation_usable: bool
    ) -> str:
        if summary.get("lighting_quality") in {"low", "very_low"} or summary.get(
            "blur_quality"
        ) in {"low", "very_low"}:
            return "low"
        if strength == "strong":
            return "high"
        if strength == "medium" or orientation_usable:
            return "medium"
        return "low"

    @staticmethod
    def _device_context_state(item: dict[str, Any]) -> str:
        if item.get("collection_screen_context") == "front_camera_collection_device":
            return "collection_screen_context_known"
        return PriVTEPreprocessorV2Extractor._device_context_state(item)

    @staticmethod
    def _engagement_state(
        item: dict[str, Any], observability: str, device_context: str
    ) -> str:
        if observability in {
            "unusable_no_readable_frames",
            "poor_visual_quality",
            "limited_no_face_or_device_context",
        }:
            return "not_reliably_observable"
        strength = item.get("hand_device_evidence_strength")
        if strength == "strong":
            return "confirmed_hand_device_interaction_proxy"
        if strength == "medium":
            return "possible_hand_device_interaction_proxy"
        if item.get("screen_gaze_proxy"):
            if (
                item.get("hand_visibility_level") in USABLE
                and item.get("temporal_support_level") in {"medium", "high"}
                and item.get("v2_effective_motion_confounding_level") in {"none", "low"}
            ):
                return "passive_screen_oriented_proxy"
            return "device_oriented_low_action_interval"
        if item.get("visible_external_device_level") in VISIBLE:
            return "device_visible_no_confirmed_interaction"
        return "no_device_engagement_observed"

    @staticmethod
    def _dominant_behavior_state(
        *,
        observability: str,
        device_context: str,
        engagement_state: str,
        interaction_rhythm: str,
        posture_state: str,
    ) -> str:
        state = PriVTEPreprocessorV2Extractor._dominant_behavior_state(
            observability=observability,
            device_context=device_context,
            engagement_state=engagement_state,
            interaction_rhythm=interaction_rhythm,
            posture_state=posture_state,
        )
        if (
            state == "device_visible_no_confirmed_engagement"
            and device_context == "collection_screen_context_known"
            and engagement_state == "no_device_engagement_observed"
        ):
            return "no_relevant_device_behavior_observed"
        return state

    @staticmethod
    def _state_confidence(item: dict[str, Any], observability: str) -> str:
        if observability == "limited_no_observable_subject_context":
            return "low"
        return PriVTEPreprocessorV2Extractor._state_confidence(item, observability)

    @staticmethod
    def _interaction_rhythm_state(item: dict[str, Any]) -> str:
        return str(
            item.get(
                "interaction_rhythm_v31",
                "no_repetitive_interaction_proxy",
            )
        )

    @staticmethod
    def _screen_orientation_component_state(item: dict[str, Any]) -> str:
        if item.get("screen_gaze_proxy"):
            return "sustained_screen_orientation_proxy"
        if item.get("v2_effective_motion_confounding_level") in {"elevated", "high"}:
            return "screen_orientation_motion_confounded"
        if item.get("face_camera_alignment_level") in VISIBLE:
            return "device_visible_orientation_not_estimated"
        return "screen_orientation_not_observable"

    def _window_state(self, item: dict[str, Any]) -> dict[str, Any]:
        state = super()._window_state(item)
        components = state["component_states"]
        quality = state["quality_gates"]
        components.update(
            {
                "collection_screen_context": item.get(
                    "collection_screen_context", "not_declared"
                ),
                "visible_external_device": item.get(
                    "visible_external_device_level", "none"
                ),
                "visible_external_device_source": item.get(
                    "visible_external_device_source", "none"
                ),
                "face_camera_alignment": item.get(
                    "face_camera_alignment_level", "none"
                ),
                "screen_orientation_basis": item.get(
                    "screen_orientation_basis", "not_computed"
                ),
                "foreground_hand_support": item.get(
                    "foreground_hand_level", "none"
                ),
                "hand_face_overlap": item.get(
                    "hand_face_overlap_level", "none"
                ),
                "front_screen_tip_motion": item.get(
                    "front_screen_tip_motion_level", "none"
                ),
            }
        )
        # Keep the inherited compatibility field tied to what is actually
        # observable in the image. Protocol-known collection context must not
        # make a visually weak window appear highly observable.
        quality["device_visibility"] = self._visual_context_observability(item)
        quality["visual_context_observability"] = quality["device_visibility"]
        quality["collection_context_known"] = (
            "yes"
            if item.get("collection_screen_context")
            == "front_camera_collection_device"
            else "no"
        )
        quality["external_device_visibility"] = item.get(
            "visible_external_device_level", "none"
        )
        return state

    @classmethod
    def _window_observability_state(cls, item: dict[str, Any]) -> str:
        """Gate observability using image evidence, never protocol context alone."""

        if item.get("sampled_frame_count", 0) <= 0:
            return "unusable_no_readable_frames"
        poor_quality = item.get("lighting_quality") in {"very_low", "low"} or item.get(
            "blur_quality"
        ) in {"very_low", "low"}
        visual_support = cls._visual_context_observability(item)
        if visual_support in {"none", "not_computed"}:
            return "poor_visual_quality" if poor_quality else "limited_no_observable_subject_context"
        if poor_quality:
            return "partial_quality_limited"
        return "usable_proxy_window"

    @staticmethod
    def _visual_context_observability(item: dict[str, Any]) -> str:
        priority = {
            "not_computed": 0,
            "none": 1,
            "low": 2,
            "medium": 3,
            "high": 4,
            "very_high": 5,
        }
        candidates = (
            str(item.get("face_camera_alignment_level", "not_computed")),
            str(item.get("face_visibility_level", "not_computed")),
            str(item.get("foreground_hand_level", "not_computed")),
            str(item.get("visible_external_device_level", "not_computed")),
        )
        return max(candidates, key=lambda value: priority.get(value, 0))

    @classmethod
    def _ordered_evidence_ledger(
        cls,
        windows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ledger = PriVTEPreprocessorV3Extractor._ordered_evidence_ledger(windows)
        for item, window in zip(ledger, windows, strict=False):
            components = window.get("component_states", {})
            replacements = {
                "device_visibility": (
                    "collection_screen_context",
                    str(components.get("collection_screen_context", "not_declared")),
                ),
                "hand_device_strength": (
                    "hand_screen_interaction_strength",
                    str(components.get("hand_device_evidence_strength", "none")),
                ),
                "hand_device_spatial_support": (
                    "foreground_hand_support",
                    str(components.get("foreground_hand_support", "none")),
                ),
            }
            for claim in item.get("claims", []):
                name = str(claim.get("name"))
                if name in replacements:
                    claim["name"], claim["value"] = replacements[name]
            typed = []
            for claim in item.get("typed_claims", []):
                name, separator, value = str(claim).partition("=")
                if separator and name in replacements:
                    new_name, new_value = replacements[name]
                    typed.append(f"{new_name}={new_value}")
                else:
                    typed.append(str(claim))
            typed.extend(
                [
                    "visible_external_device="
                    + str(components.get("visible_external_device", "none")),
                    "face_camera_alignment="
                    + str(components.get("face_camera_alignment", "none")),
                    "screen_orientation_basis="
                    + str(components.get("screen_orientation_basis", "not_computed")),
                    "front_screen_tip_motion="
                    + str(components.get("front_screen_tip_motion", "none")),
                    "hand_face_overlap="
                    + str(components.get("hand_face_overlap", "none")),
                ]
            )
            item["typed_claims"] = typed
            source_map = {
                "collection_screen_context": ["collection_protocol"],
                "visible_external_device": [
                    "object_detector",
                    "geometric_corroboration",
                ],
                "screen_orientation": ["face_mesh_camera_alignment"],
                "screen_orientation_basis": ["face_mesh_camera_alignment"],
                "face_camera_alignment": ["face_mesh_camera_alignment"],
                "posture": ["face_geometry", "motion_confounding"],
                "hand_screen_interaction_strength": [
                    "hand_landmarks",
                    "foreground_hand_geometry",
                    "index_tip_temporal_motion",
                    "motion_confounding",
                ],
                "foreground_hand_support": ["hand_landmarks"],
                "front_screen_tip_motion": [
                    "index_tip_temporal_motion",
                    "global_motion_subtraction",
                ],
                "hand_face_overlap": ["hand_landmarks", "face_box"],
                "operation_rhythm": ["index_tip_temporal_motion"],
                "auxiliary_eye_openness": ["face_landmarks"],
                "auxiliary_mouth_or_facial_geometry": ["face_landmarks"],
            }
            item["claims"] = [
                {
                    "name": name,
                    "value": value,
                    "claim_level": "canonical_observation",
                    "source_components": source_map.get(
                        name, ["derived_local_component"]
                    ),
                    "observability": item.get("observability"),
                    "confidence": item.get("confidence"),
                }
                for name, separator, value in (
                    typed_claim.partition("=") for typed_claim in typed
                )
                if separator
            ]
            item["quality_claims"] = [
                claim.replace(
                    "device_visibility=", "visual_context_observability=", 1
                )
                if str(claim).startswith("device_visibility=")
                else claim
                for claim in item.get("quality_claims", [])
            ]
        return ledger
