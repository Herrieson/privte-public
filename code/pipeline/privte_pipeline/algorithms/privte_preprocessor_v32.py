"""PriVTE V3.2 scene gating for fixed front-camera recordings.

V3.2 adds a scene-observability layer before behavior interpretation. It uses
only local, coarse frame statistics and detector presence signals to separate
black/covered, empty, temporarily absent, partial, multi-person, displaced,
uncertain, and usable windows. Non-usable windows cannot become negative
behavior evidence merely because no interaction was observed.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .privte_preprocessor_v31 import PriVTEPreprocessorV31Extractor


NON_USABLE_SCENES = {
    "black_or_lens_covered",
    "empty_scene",
    "participant_leave_and_return",
    "participant_temporarily_absent",
    "partial_or_off_camera",
    "camera_or_lens_obstruction_change",
    "subject_presence_uncertain",
}

BEHAVIOR_ALLOWED_SCENES = {
    "usable_observation",
    "usable_with_multi_person_warning",
}


class PriVTEPreprocessorV32Extractor(PriVTEPreprocessorV31Extractor):
    """Front-camera scene gating followed by V3.1 observable behavior cues."""

    name = "privte_preprocessor_v32"
    version = "v3.2"
    feature_schema_version = "privte_evidence_v3_2_scene_gated_v3_contract"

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
        scene = self._scene_summary(frame_metrics, motion_metrics)
        summary.update(scene)
        if not scene["behavior_analysis_allowed"]:
            summary.update(
                {
                    "hand_device_evidence_strength": "none",
                    "device_interaction_status": "scene_gated",
                    "hand_device_interaction_proxy": False,
                    "interaction_intensity": "none",
                    "interaction_rhythm_v31": "scene_gated_no_operation_claim",
                    "screen_gaze_proxy": False,
                    "stable_screen_context": False,
                    "posture_state": "not_reliably_observable",
                    "event_confidence": "low",
                }
            )
        return summary

    def _scene_summary(
        self,
        frame_metrics: list[dict[str, Any]],
        motion_metrics: list[dict[str, Any]],
    ) -> dict[str, Any]:
        count = max(len(frame_metrics), 1)
        black_flags = [self._black_or_covered_frame(frame) for frame in frame_metrics]
        presence_flags = [self._subject_present(frame) for frame in frame_metrics]
        partial_flags = [self._partial_subject(frame) for frame in frame_metrics]
        face_support_flags = [
            bool(frame.get("face_visible") or frame.get("face_mesh_visible"))
            for frame in frame_metrics
        ]
        subject_without_face_flags = [
            present and not face_supported
            for present, face_supported in zip(
                presence_flags, face_support_flags, strict=False
            )
        ]
        multi_flags = [
            int(frame.get("face_count", 0) or 0) > 1
            or int(frame.get("person_count", 0) or 0) > 1
            for frame in frame_metrics
        ]
        border_motion = [
            float(item.get("border_motion", 0.0)) for item in motion_metrics
        ]
        global_motion = [
            float(item.get("global_motion", 0.0)) for item in motion_metrics
        ]
        black_ratio = sum(black_flags) / count
        presence_ratio = sum(presence_flags) / count
        absence_ratio = 1.0 - presence_ratio
        partial_ratio = sum(partial_flags) / count
        face_support_ratio = sum(face_support_flags) / count
        subject_without_face_ratio = sum(subject_without_face_flags) / count
        multi_ratio = sum(multi_flags) / count
        camera_shift_ratio = sum(
            value >= float(self.config.get("scene_camera_border_motion_threshold", 0.08))
            for value in border_motion
        ) / max(len(border_motion), 1)
        motion_signal = max(global_motion or [0.0])

        black_threshold = float(self.config.get("scene_black_window_ratio", 0.8))
        absent_threshold = float(self.config.get("scene_empty_presence_ratio", 0.1))
        if black_ratio >= black_threshold:
            status = "black_or_lens_covered"
        elif presence_ratio <= absent_threshold:
            status = (
                "empty_scene"
                if motion_signal
                < float(self.config.get("scene_empty_motion_threshold", 0.02))
                else "subject_presence_uncertain"
            )
        elif camera_shift_ratio >= float(
            self.config.get("scene_camera_shift_pair_ratio", 0.5)
        ):
            status = "camera_or_lens_obstruction_change"
        elif self._leave_and_return(presence_flags):
            status = "participant_leave_and_return"
        elif absence_ratio >= float(
            self.config.get("scene_temporary_absence_ratio", 0.25)
        ):
            status = "participant_temporarily_absent"
        elif (
            partial_ratio
            >= float(self.config.get("scene_partial_subject_ratio", 0.5))
            or (
                face_support_ratio == 0.0
                and subject_without_face_ratio
                >= float(self.config.get("scene_partial_subject_ratio", 0.5))
            )
        ):
            status = "partial_or_off_camera"
        elif multi_ratio >= float(
            self.config.get("scene_multi_person_window_ratio", 0.25)
        ):
            status = "usable_with_multi_person_warning"
        else:
            status = "usable_observation"

        subject_presence = (
            "not_observed"
            if presence_ratio <= absent_threshold
            else "intermittent"
            if absence_ratio >= 0.25
            else "observed"
        )
        return {
            "scene_status": status,
            "behavior_analysis_allowed": status in BEHAVIOR_ALLOWED_SCENES,
            "subject_presence": subject_presence,
            "subject_presence_level": self._ratio_bin(presence_ratio),
            "black_or_covered_level": self._ratio_bin(black_ratio),
            "partial_subject_level": self._ratio_bin(partial_ratio),
            "multi_person_scene_level": self._ratio_bin(multi_ratio),
            "camera_stability": (
                "camera_or_lens_change_candidate"
                if camera_shift_ratio
                >= float(self.config.get("scene_camera_shift_pair_ratio", 0.5))
                else "stable_or_not_displaced"
            ),
            "scene_quality_gate_reason": self._scene_gate_reason(status),
        }

    def _black_or_covered_frame(self, frame: dict[str, Any]) -> bool:
        return bool(
            float(frame.get("_mean_luminance_internal", 255.0))
            <= float(self.config.get("scene_black_mean_luminance", 18.0))
            and float(frame.get("_luminance_std_internal", 255.0))
            <= float(self.config.get("scene_black_luminance_std", 12.0))
            and float(frame.get("_edge_density_internal", 1.0))
            <= float(self.config.get("scene_black_edge_density", 0.01))
            and float(frame.get("_dark_pixel_ratio_internal", 0.0))
            >= float(self.config.get("scene_black_dark_pixel_ratio", 0.9))
        )

    @staticmethod
    def _subject_present(frame: dict[str, Any]) -> bool:
        return bool(
            frame.get("face_visible")
            or frame.get("face_mesh_visible")
            or frame.get("hand_visible")
            or int(frame.get("person_count", 0) or 0) > 0
        )

    @staticmethod
    def _partial_subject(frame: dict[str, Any]) -> bool:
        face_box = frame.get("_face_box_internal")
        if not face_box:
            # A per-frame face miss is not enough to declare the subject out of
            # frame. Window-level logic separately handles micro-clips with no
            # face support at all but persistent body/hand presence.
            return False
        center_x = (float(face_box["x1"]) + float(face_box["x2"])) / 2.0
        center_y = (float(face_box["y1"]) + float(face_box["y2"])) / 2.0
        center_outside = not (0.08 <= center_x <= 0.92 and 0.08 <= center_y <= 0.92)
        return bool(center_outside)

    def _leave_and_return(self, presence: list[bool]) -> bool:
        minimum_run = int(self.config.get("scene_leave_return_min_absent_frames", 2))
        if len(presence) < minimum_run + 2 or not presence[0] or not presence[-1]:
            return False
        longest = current = 0
        for observed in presence[1:-1]:
            current = 0 if observed else current + 1
            longest = max(longest, current)
        return longest >= minimum_run

    @staticmethod
    def _scene_gate_reason(status: str) -> str:
        return {
            "usable_observation": "none",
            "black_or_lens_covered": "low_information_dark_frames",
            "empty_scene": "no_subject_observed_in_stable_scene",
            "subject_presence_uncertain": "no_detector_support_but_motion_present",
            "participant_leave_and_return": "subject_absent_then_returned",
            "participant_temporarily_absent": "subject_presence_intermittent",
            "partial_or_off_camera": "subject_partially_out_of_frame",
            "multi_person_interference": "multiple_people_or_faces_observed",
            "usable_with_multi_person_warning": "multiple_people_or_faces_observed",
            "camera_or_lens_obstruction_change": "fixed_camera_border_motion_or_lens_obstruction_change",
        }.get(status, "unknown_scene_gate")

    def _summarize_frame_analyses(
        self, analyses: list[dict[str, Any]]
    ) -> dict[str, Any]:
        frame_summary = super()._summarize_frame_analyses(analyses)
        readable = [item for item in analyses if item.get("sampled_frame_count", 0) > 0]
        counts = Counter(str(item.get("scene_status", "unknown")) for item in readable)
        usable = counts["usable_observation"] + counts[
            "usable_with_multi_person_warning"
        ]
        quality = frame_summary["quality_summary"]
        quality["scene_status_counts"] = dict(counts)
        quality["scene_usable_window_count"] = usable
        quality["scene_gated_window_count"] = max(len(readable) - usable, 0)
        quality["scene_usable_observation_level"] = self._ratio_bin(
            usable / max(len(readable), 1)
        )
        quality["session_scene_status"] = self._session_scene_status(counts, len(readable))
        if readable and usable == 0:
            quality["overall_data_sufficiency"] = (
                "insufficient_observable_video_evidence"
            )
        frame_summary["global_features"]["scene_status_counts"] = dict(counts)
        frame_summary["global_features"]["scene_usable_window_count"] = usable
        frame_summary["frame_analysis_summary"]["scene_status_counts"] = dict(counts)
        frame_summary["frame_analysis_summary"]["scene_usable_window_count"] = usable
        frame_summary["status"] = "preprocessor_v32_scene_gated_front_camera_analysis"
        return frame_summary

    @staticmethod
    def _session_scene_status(counts: Counter[str], total: int) -> str:
        if total <= 0:
            return "unreadable_or_no_sampled_scene"
        if counts["black_or_lens_covered"] == total:
            return "persistent_black_or_lens_covered"
        if counts["empty_scene"] == total:
            return "persistent_empty_scene"
        usable = counts["usable_observation"] + counts[
            "usable_with_multi_person_warning"
        ]
        if usable == 0:
            return "no_usable_observation_windows"
        if usable == total:
            return "all_sampled_windows_usable"
        return "mixed_usable_and_scene_gated_windows"

    @classmethod
    def _window_observability_state(cls, item: dict[str, Any]) -> str:
        status = str(item.get("scene_status", "usable_observation"))
        mapping = {
            "black_or_lens_covered": "unusable_black_or_lens_covered",
            "empty_scene": "unusable_empty_scene",
            "participant_leave_and_return": "limited_participant_leave_return",
            "participant_temporarily_absent": "limited_participant_temporarily_absent",
            "partial_or_off_camera": "limited_partial_or_off_camera",
            "multi_person_interference": "limited_multi_person_interference",
            "camera_or_lens_obstruction_change": "limited_camera_or_lens_change",
            "subject_presence_uncertain": "limited_subject_presence_uncertain",
        }
        if status in mapping:
            return mapping[status]
        return super()._window_observability_state(item)

    @staticmethod
    def _engagement_state(
        item: dict[str, Any], observability: str, device_context: str
    ) -> str:
        if item.get("scene_status") in NON_USABLE_SCENES:
            return "not_reliably_observable"
        return PriVTEPreprocessorV31Extractor._engagement_state(
            item, observability, device_context
        )

    @staticmethod
    def _screen_orientation_component_state(item: dict[str, Any]) -> str:
        if item.get("scene_status") in NON_USABLE_SCENES:
            return "screen_orientation_not_observable"
        return PriVTEPreprocessorV31Extractor._screen_orientation_component_state(item)

    @staticmethod
    def _posture_component_state(item: dict[str, Any]) -> str:
        if item.get("scene_status") in NON_USABLE_SCENES:
            return "posture_not_reliably_estimable"
        return PriVTEPreprocessorV31Extractor._posture_component_state(item)

    @staticmethod
    def _dominant_behavior_state(
        *,
        observability: str,
        device_context: str,
        engagement_state: str,
        interaction_rhythm: str,
        posture_state: str,
    ) -> str:
        scene_states = {
            "unusable_black_or_lens_covered": "scene_unobservable_black_or_covered",
            "unusable_empty_scene": "scene_unobservable_empty",
            "limited_participant_leave_return": "participant_leave_return_observation",
            "limited_participant_temporarily_absent": "participant_temporarily_absent_observation",
            "limited_partial_or_off_camera": "partial_or_off_camera_observation",
            "limited_multi_person_interference": "multi_person_scene_interference",
            "limited_camera_or_lens_change": "camera_or_lens_obstruction_change_observation",
            "limited_subject_presence_uncertain": "subject_presence_uncertain_observation",
        }
        if observability in scene_states:
            return scene_states[observability]
        return PriVTEPreprocessorV31Extractor._dominant_behavior_state(
            observability=observability,
            device_context=device_context,
            engagement_state=engagement_state,
            interaction_rhythm=interaction_rhythm,
            posture_state=posture_state,
        )

    def _window_state(self, item: dict[str, Any]) -> dict[str, Any]:
        state = super()._window_state(item)
        state["component_states"].update(
            {
                "scene_status": item.get("scene_status", "unknown"),
                "subject_presence": item.get("subject_presence", "unknown"),
                "camera_stability": item.get("camera_stability", "unknown"),
                "behavior_analysis_allowed": (
                    "yes" if item.get("behavior_analysis_allowed") else "no"
                ),
            }
        )
        state["quality_gates"].update(
            {
                "scene_observability": item.get("scene_status", "unknown"),
                "scene_gate_reason": item.get("scene_quality_gate_reason", "unknown"),
            }
        )
        return state

    @classmethod
    def _ordered_evidence_ledger(
        cls, windows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ledger = super()._ordered_evidence_ledger(windows)
        behavior_names = {
            "screen_orientation",
            "posture",
            "hand_screen_interaction_strength",
            "foreground_hand_support",
            "operation_rhythm",
            "hand_like_activity_near_device",
            "front_screen_tip_motion",
            "auxiliary_eye_openness",
            "auxiliary_mouth_or_facial_geometry",
            "face_camera_alignment",
        }
        for record, window in zip(ledger, windows, strict=False):
            components = window.get("component_states", {})
            status = str(components.get("scene_status", "unknown"))
            additions = [
                f"scene_status={status}",
                "subject_presence=" + str(components.get("subject_presence", "unknown")),
                "camera_stability=" + str(components.get("camera_stability", "unknown")),
                "behavior_analysis_allowed="
                + str(components.get("behavior_analysis_allowed", "no")),
            ]
            if status in NON_USABLE_SCENES:
                record["typed_claims"] = [
                    claim
                    for claim in record.get("typed_claims", [])
                    if str(claim).partition("=")[0] not in behavior_names
                ]
                record["claims"] = [
                    claim
                    for claim in record.get("claims", [])
                    if str(claim.get("name")) not in behavior_names
                ]
                record["evidence_role"] = "quality_limitation"
            elif (
                status == "usable_with_multi_person_warning"
                and record.get("evidence_role") == "counterevidence_when_observable"
            ):
                # Background people should not invalidate all subject-facing cues,
                # but absence of an action is not reliable negative evidence when
                # attribution may be ambiguous.
                record["evidence_role"] = "weak_context"
            for typed in additions:
                name, _, value = typed.partition("=")
                record["typed_claims"].append(typed)
                record["claims"].append(
                    {
                        "name": name,
                        "value": value,
                        "claim_level": "canonical_observation",
                        "source_components": ["scene_observability_gate"],
                        "observability": record.get("observability"),
                        "confidence": record.get("confidence"),
                    }
                )
        return ledger

    @staticmethod
    def _component_summary(
        *,
        global_features: dict[str, Any],
        quality: dict[str, Any],
        windows: list[dict[str, Any]],
        temporal: dict[str, Any],
    ) -> dict[str, Any]:
        behavior_windows = [
            item for item in windows if _behavior_analysis_allowed(item)
        ]
        behavior_temporal = dict(temporal)
        behavior_temporal["longest_passive_screen_streak"] = (
            _longest_scene_safe_state_streak(
                behavior_windows,
                {
                    "passive_screen_oriented_proxy",
                    "close_posture_passive_screen_proxy",
                },
            )
        )
        summary = PriVTEPreprocessorV31Extractor._component_summary(
            global_features=global_features,
            quality=quality,
            windows=behavior_windows,
            temporal=behavior_temporal,
        )
        summary["scene_observability"] = {
            "session_scene_status": quality.get("session_scene_status", "unknown"),
            "scene_status_counts": quality.get("scene_status_counts", {}),
            "usable_window_count": quality.get("scene_usable_window_count", 0),
            "gated_window_count": quality.get("scene_gated_window_count", 0),
            "usable_observation_level": quality.get(
                "scene_usable_observation_level", "none"
            ),
        }
        return summary

    @staticmethod
    def _transition_candidates(
        *,
        windows: list[dict[str, Any]],
        ledger: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        candidates = PriVTEPreprocessorV31Extractor._transition_candidates(
            windows=windows,
            ledger=ledger,
            limit=limit,
        )
        allowed_ids = {
            record.get("evidence_id")
            for record, window in zip(ledger, windows, strict=False)
            if _behavior_analysis_allowed(window)
        }
        return [
            item
            for item in candidates
            if set(item.get("supporting_evidence_ids", [])) <= allowed_ids
        ]

    def _behavior_timeline(
        self,
        *,
        windows: list[dict[str, Any]],
        component_summary: dict[str, Any],
        limit: int,
    ) -> list[str]:
        behavior_windows = [
            item for item in windows if _behavior_analysis_allowed(item)
        ]
        gated_count = len(windows) - len(behavior_windows)
        if not behavior_windows:
            return [
                "Across sampled windows: scene observability was insufficient for reliable behavior interpretation; absence of a behavior claim is not counterevidence."
            ]
        timeline = PriVTEPreprocessorV31Extractor._behavior_timeline(
            self,
            windows=behavior_windows,
            component_summary=component_summary,
            limit=limit,
        )
        if gated_count and len(timeline) < limit:
            timeline.append(
                "Across other sampled windows: scene observability gating limited behavior interpretation; those windows were treated as quality limitations only."
            )
        return timeline[:limit]

    @staticmethod
    def _episode_summary(
        *,
        windows: list[dict[str, Any]],
        stateful: dict[str, Any],
        component_summary: dict[str, Any],
        limit: int,
    ) -> list[dict[str, Any]]:
        behavior_windows = [
            item for item in windows if _behavior_analysis_allowed(item)
        ]
        if not behavior_windows:
            return []
        episodes = PriVTEPreprocessorV31Extractor._episode_summary(
            windows=behavior_windows,
            stateful=stateful,
            component_summary=component_summary,
            limit=limit,
        )
        safe_episodes: list[dict[str, Any]] = []
        for episode in episodes:
            supporting_ids = _scene_safe_episode_supporting_ids(
                str(episode.get("episode_type", "")), windows
            )
            if (
                episode.get("episode_type") == "low_observed_behavior_episode"
                and not supporting_ids
            ):
                continue
            episode["supporting_evidence_ids"] = supporting_ids
            safe_episodes.append(episode)
        return safe_episodes

    @staticmethod
    def _v3_evidence_balance(
        *,
        windows: list[dict[str, Any]],
        ledger: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
        episodes: list[dict[str, Any]],
        component_summary: dict[str, Any],
    ) -> dict[str, Any]:
        behavior_pairs = [
            (window, record)
            for window, record in zip(windows, ledger, strict=False)
            if _behavior_analysis_allowed(window)
        ]
        behavior_windows = [item[0] for item in behavior_pairs]
        behavior_ledger = [item[1] for item in behavior_pairs]
        gated_pairs = [
            (window, record)
            for window, record in zip(windows, ledger, strict=False)
            if not _behavior_analysis_allowed(window)
        ]

        if behavior_windows:
            balance = PriVTEPreprocessorV31Extractor._v3_evidence_balance(
                windows=behavior_windows,
                ledger=behavior_ledger,
                transitions=transitions,
                episodes=episodes,
                component_summary=component_summary,
            )
        else:
            balance = {
                "positive_evidence": [],
                "counterevidence": [],
                "quality_limitations": [],
                "interpretation_policy": [
                    "the sampled video evidence is scene-gated and insufficient for behavior interpretation",
                    "absence of a behavior claim is not counterevidence",
                ],
            }

        strict_counter_ids = {
            record.get("evidence_id")
            for window, record in behavior_pairs
            if _scene_status(window) == "usable_observation"
            and _state_confidence(window) in {"medium", "high"}
        }
        counterevidence = []
        for item in balance.get("counterevidence", []):
            filtered_ids = [
                evidence_id
                for evidence_id in item.get("supporting_evidence_ids", [])
                if evidence_id in strict_counter_ids
            ]
            if filtered_ids:
                counterevidence.append({**item, "supporting_evidence_ids": filtered_ids})
        balance["counterevidence"] = counterevidence

        gated_limitations = [
            {
                "evidence_id": record.get("evidence_id"),
                "limitations": [
                    "scene_observability_gate=" + _scene_status(window),
                    "behavior_absence_cannot_be_interpreted",
                ],
            }
            for window, record in gated_pairs
        ]
        balance["quality_limitations"] = (
            gated_limitations + list(balance.get("quality_limitations", []))
        )[:6]
        balance["interpretation_policy"] = list(
            dict.fromkeys(
                [
                    *balance.get("interpretation_policy", []),
                    "scene-gated windows are quality limitations and cannot support behavioral counterevidence",
                    "multi-person warning windows may support cautious context but not absence-based counterevidence",
                ]
            )
        )
        return balance

    @staticmethod
    def _reliability_note(
        *,
        quality: dict[str, Any],
        component_summary: dict[str, Any],
        windows: list[dict[str, Any]],
    ) -> list[str]:
        behavior_windows = [
            item for item in windows if _behavior_analysis_allowed(item)
        ]
        notes = PriVTEPreprocessorV31Extractor._reliability_note(
            quality=quality,
            component_summary=component_summary,
            windows=behavior_windows,
        )
        gated_count = len(windows) - len(behavior_windows)
        if not behavior_windows:
            notes.insert(
                0,
                "All sampled windows were scene-gated, so behavioral absence must not be interpreted as counterevidence.",
            )
        elif gated_count:
            notes.insert(
                0,
                "Some sampled windows were scene-gated and contribute quality limitations only, not behavioral counterevidence.",
            )
        return list(dict.fromkeys(notes))[:5]

    @staticmethod
    def _observation_scope(
        *,
        session: dict[str, Any],
        video: dict[str, Any],
        quality: dict[str, Any],
        windows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        scope = PriVTEPreprocessorV31Extractor._observation_scope(
            session=session,
            video=video,
            quality=quality,
            windows=windows,
        )
        scope["scene_gating"] = "fixed_front_camera_scene_observability_v32"
        scope["session_scene_status"] = quality.get("session_scene_status", "unknown")
        scope["scene_usable_window_count"] = quality.get(
            "scene_usable_window_count", 0
        )
        if int(quality.get("scene_usable_window_count", 0) or 0) == 0:
            scope["quality_overall"] = "insufficient_observable_video_evidence"
        return scope


def _scene_status(window: dict[str, Any]) -> str:
    return str(window.get("component_states", {}).get("scene_status", "unknown"))


def _behavior_analysis_allowed(window: dict[str, Any]) -> bool:
    return (
        str(
            window.get("component_states", {}).get(
                "behavior_analysis_allowed", "no"
            )
        ).lower()
        == "yes"
    )


def _state_confidence(window: dict[str, Any]) -> str:
    return str(window.get("quality_gates", {}).get("state_confidence", "unknown"))


def _longest_scene_safe_state_streak(
    windows: list[dict[str, Any]], states: set[str]
) -> int:
    longest = current = 0
    previous_order: int | None = None
    for window in windows:
        order = int(window.get("window_order", 0) or 0)
        state = str(window.get("dominant_behavior_state", ""))
        contiguous = previous_order is not None and order == previous_order + 1
        if state in states:
            current = current + 1 if contiguous else 1
            longest = max(longest, current)
        else:
            current = 0
        previous_order = order
    return longest


def _scene_safe_episode_supporting_ids(
    episode_type: str,
    windows: list[dict[str, Any]],
) -> list[str]:
    states_by_episode = {
        "repeated_operation_episode": {
            "confirmed_repetitive_interaction_proxy",
            "confirmed_interaction_proxy",
            "possible_repeated_interaction_proxy",
        },
        "ambiguous_device_region_motion_episode": {
            "weak_device_region_motion_proxy",
        },
        "motion_confounded_device_context_episode": {
            "motion_confounded_device_context",
        },
        "passive_viewing_episode": {
            "passive_screen_oriented_proxy",
            "close_posture_passive_screen_proxy",
        },
        "look_away_return_or_pause_resume_episode": {
            "confirmed_repetitive_interaction_proxy",
            "confirmed_interaction_proxy",
            "possible_repeated_interaction_proxy",
            "possible_interaction_proxy",
            "passive_screen_oriented_proxy",
            "device_visible_no_confirmed_engagement",
        },
        "close_or_forward_posture_episode": {
            "close_posture_passive_screen_proxy",
        },
        "low_observed_behavior_episode": {
            "device_visible_no_confirmed_engagement",
            "no_relevant_device_behavior_observed",
        },
    }
    target_states = states_by_episode.get(episode_type, set())
    ids: list[str] = []
    for index, window in enumerate(windows, start=1):
        if not _behavior_analysis_allowed(window):
            continue
        if (
            episode_type == "low_observed_behavior_episode"
            and _scene_status(window) != "usable_observation"
        ):
            continue
        state = str(window.get("dominant_behavior_state", ""))
        local = window.get("local_proxy_counts", {})
        if state in target_states or (
            episode_type == "auxiliary_mouth_or_facial_geometry_episode"
            and int(local.get("facial_action_proxy_count", 0) or 0) > 0
        ):
            ids.append(f"W{index:02d}")
    return ids[:8]
