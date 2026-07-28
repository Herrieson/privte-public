"""PriVTE preprocessor v3.

V3 rebuilds the public evidence contract around behavior-rich, privacy-filtered
component summaries and time-ordered observations. It reuses V2 local visual
proxies as the internal signal source, but does not expose V2 debug fields as
LLM-facing evidence.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..schemas.preprocessor_v3 import (
    PREPROCESSOR_V3_SCHEMA_VERSION,
    build_v3_evidence,
)
from .privte_preprocessor_v2 import PriVTEPreprocessorV2Extractor


VISIBLE_LEVELS = {"low", "medium", "high", "very_high"}
USABLE_LEVELS = {"medium", "high", "very_high"}
STRONG_LEVELS = {"high", "very_high"}
STAGE_ORDER = {"early": 0, "middle": 1, "late": 2}


class PriVTEPreprocessorV3Extractor(PriVTEPreprocessorV2Extractor):
    """Behavior-rich V3 evidence protocol over local visual proxies."""

    name = "privte_preprocessor_v3"
    version = "v3"
    feature_schema_version = PREPROCESSOR_V3_SCHEMA_VERSION

    def extract(self, person_record: dict[str, Any]) -> dict[str, Any]:
        evidence = super().extract(person_record)
        sample_id = f"evidence_{person_record['person_uid']}"
        feature_blocks = _as_dict(evidence.get("feature_blocks"))
        preprocessor = _as_dict(feature_blocks.get("preprocessor_evidence"))
        video = _as_dict(feature_blocks.get("video_proxy_summary"))
        v3_evidence = self._build_v3_evidence(
            sample_id=sample_id,
            preprocessor=preprocessor,
            video=video,
        )
        evidence["extractor"] = self.metadata
        evidence["feature_blocks"]["v3_evidence"] = v3_evidence
        evidence["feature_blocks"]["preprocessor_v3_evidence"] = v3_evidence
        evidence["feature_blocks"]["video_proxy_summary"]["status"] = (
            "preprocessor_v3_behavior_timeline_from_local_visual_proxies"
        )
        evidence["limitations"] = sorted(
            set(_as_list(evidence.get("limitations")))
            | {
                "v3_reuses_local_visual_proxy_layer",
                "v3_outputs_relative_stage_behavior_timeline_only",
                "v3_component_summaries_are_privacy_filtered",
            }
        )
        return evidence

    def _build_v3_evidence(
        self,
        *,
        sample_id: str,
        preprocessor: dict[str, Any],
        video: dict[str, Any],
    ) -> dict[str, Any]:
        session = _as_dict(preprocessor.get("session_metadata"))
        global_features = _as_dict(preprocessor.get("global_features"))
        quality = _as_dict(preprocessor.get("quality_summary"))
        stateful = _as_dict(global_features.get("stateful_behavior_summary"))
        windows = _sorted_windows(_as_list(stateful.get("per_window_states")))
        event_windows = _as_list(preprocessor.get("event_windows"))
        temporal = _as_dict(global_features.get("temporal_behavior_summary"))

        component_summary = self._component_summary(
            global_features=global_features,
            quality=quality,
            windows=windows,
            temporal=temporal,
        )
        ordered_evidence_ledger = self._ordered_evidence_ledger(windows)
        transition_candidates = self._transition_candidates(
            windows=windows,
            ledger=ordered_evidence_ledger,
            limit=int(self.config.get("v3_transition_candidate_limit", 6)),
        )
        behavior_timeline = self._behavior_timeline(
            windows=windows,
            component_summary=component_summary,
            limit=int(self.config.get("v3_behavior_timeline_limit", 8)),
        )
        episode_summary = self._episode_summary(
            windows=windows,
            stateful=stateful,
            component_summary=component_summary,
            limit=int(self.config.get("v3_episode_summary_limit", 4)),
        )
        evidence_balance = self._v3_evidence_balance(
            windows=windows,
            ledger=ordered_evidence_ledger,
            transitions=transition_candidates,
            episodes=episode_summary,
            component_summary=component_summary,
        )
        reliability_note = self._reliability_note(
            quality=quality,
            component_summary=component_summary,
            windows=windows,
        )
        if not ordered_evidence_ledger:
            transition_candidates = []
            behavior_timeline = [
                "No canonical observable video window was available; absence of "
                "a behavior claim must not be interpreted as observed absence."
            ]
            episode_summary = []
            evidence_balance = {
                "positive_evidence": [],
                "counterevidence": [],
                "quality_limitations": [
                    {
                        "limitations": [
                            "no_canonical_observable_video_window",
                            "behavior_absence_cannot_be_interpreted",
                        ]
                    }
                ],
                "interpretation_policy": [
                    "the evidence is insufficient for behavior-based risk screening",
                    "absence of a canonical window is not counterevidence",
                    "human review or recollection is required before interpretation",
                ],
            }
            reliability_note = [
                "No canonical observable video window was available, so the evidence is insufficient for behavior-based risk screening.",
                *reliability_note,
            ][:5]

        return build_v3_evidence(
            sample_id=sample_id,
            observation_scope=self._observation_scope(
                session=session,
                video=video,
                quality=quality,
                windows=windows,
            ),
            global_summary=self._global_summary(
                session=session,
                video=video,
                quality=quality,
                component_summary=component_summary,
                behavior_timeline=behavior_timeline,
            ),
            component_summary=component_summary,
            ordered_evidence_ledger=ordered_evidence_ledger,
            transition_candidates=transition_candidates,
            behavior_timeline=behavior_timeline,
            episode_summary=episode_summary,
            evidence_balance=evidence_balance,
            reliability_note=reliability_note,
            internal_debug=self._internal_debug(
                global_features=global_features,
                stateful=stateful,
                windows=windows,
                event_windows=event_windows,
                component_summary=component_summary,
            ),
        )

    @staticmethod
    def _ordered_evidence_ledger(
        windows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Expose privacy-safe typed claims while retaining relative order."""

        ledger: list[dict[str, Any]] = []
        for index, window in enumerate(windows[:12], start=1):
            components = _as_dict(window.get("component_states"))
            quality = _as_dict(window.get("quality_gates"))
            local = _as_dict(window.get("local_proxy_counts"))
            state = str(window.get("dominant_behavior_state", ""))
            claims = [
                "device_visibility=" + str(quality.get("device_visibility", "unknown")),
                "screen_orientation="
                + _public_screen_orientation(components.get("screen_orientation")),
                "posture=" + _public_posture(components.get("posture_state")),
                "hand_device_strength="
                + str(components.get("hand_device_evidence_strength", "none")),
                "hand_device_spatial_support="
                + str(components.get("hand_device_spatial_support", "none")),
                "operation_rhythm="
                + _public_operation_rhythm(components.get("interaction_rhythm")),
            ]
            hand_like = components.get("hand_like_activity_near_device")
            if hand_like not in {None, "none", "not_computed"}:
                claims.append("hand_like_activity_near_device=" + str(hand_like))
            eye_state = _public_eye_state(components.get("eye_fatigue_proxy"))
            if eye_state not in {"no_change_observed", "not_reliably_observed"}:
                claims.append("auxiliary_eye_openness=" + eye_state)
            if _int(local.get("facial_action_proxy_count")) > 0:
                claims.append("auxiliary_mouth_or_facial_geometry=observed")
            observability = _window_observability(quality, components)
            confidence = str(quality.get("state_confidence", "low"))
            ledger.append(
                {
                    "evidence_id": f"W{index:02d}",
                    "stage": str(window.get("relative_position", "unknown")),
                    "evidence_role": _window_evidence_role(state),
                    "claim_level": "canonical_observation",
                    "observability": observability,
                    "confidence": confidence,
                    "claims": [
                        _structured_claim(
                            claim,
                            observability=observability,
                            confidence=confidence,
                        )
                        for claim in claims
                    ],
                    "typed_claims": claims,
                    "quality_claims": [
                        "face_visibility="
                        + str(quality.get("face_visibility", "unknown")),
                        "hand_visibility="
                        + str(quality.get("hand_visibility", "unknown")),
                        "state_confidence="
                        + str(quality.get("state_confidence", "unknown")),
                        "motion_confounding="
                        + str(components.get("motion_confounding", "unknown")),
                    ],
                    "limitations": _window_limitations(components, quality),
                }
            )
        return ledger

    @staticmethod
    def _transition_candidates(
        *,
        windows: list[dict[str, Any]],
        ledger: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Build auditable transition candidates from adjacent coarse windows."""

        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()

        def add(
            transition_type: str,
            indices: list[int],
            strength: str,
            evidence: str,
        ) -> None:
            support = [ledger[index]["evidence_id"] for index in indices]
            key = (transition_type, tuple(support))
            if key in seen or len(candidates) >= limit:
                return
            seen.add(key)
            candidates.append(
                {
                    "evidence_id": f"T{len(candidates) + 1:02d}",
                    "claim_level": "derived_transition",
                    "transition_type": transition_type,
                    "stage_span": _ledger_stage_span(ledger, indices),
                    "strength": strength,
                    "supporting_evidence_ids": support,
                    "evidence": evidence,
                }
            )

        states = [str(window.get("dominant_behavior_state", "")) for window in windows]
        operation = {
            "confirmed_repetitive_interaction_proxy",
            "confirmed_interaction_proxy",
            "possible_repeated_interaction_proxy",
            "possible_interaction_proxy",
        }
        passive = {
            "passive_screen_oriented_proxy",
            "close_posture_passive_screen_proxy",
            "device_oriented_low_action_interval",
        }
        reduced = {
            "device_visible_no_confirmed_engagement",
            "no_relevant_device_behavior_observed",
        }
        posture_shifts: list[tuple[list[int], str]] = []
        for index in range(len(states) - 1):
            left, right = states[index], states[index + 1]
            if left in operation and right in passive:
                add(
                    "operation_to_passive_viewing",
                    [index, index + 1],
                    "medium",
                    "hand-device operation was followed by device-oriented viewing with reduced clear hand action",
                )
            elif left in passive and right in operation:
                add(
                    "passive_viewing_to_operation",
                    [index, index + 1],
                    "medium",
                    "device-oriented viewing with limited hand action was followed by hand-device operation evidence",
                )

            left_posture = _public_posture(
                _as_dict(windows[index].get("component_states")).get("posture_state")
            )
            right_posture = _public_posture(
                _as_dict(windows[index + 1].get("component_states")).get(
                    "posture_state"
                )
            )
            if (
                left_posture != right_posture
                and "unknown" not in {left_posture, right_posture}
                and "motion_confounded" not in {left_posture, right_posture}
            ):
                posture_shifts.append(
                    (
                        [index, index + 1],
                        f"observable posture changed from {left_posture} to {right_posture}",
                    )
                )

        for index in range(1, len(states) - 1):
            if (
                states[index - 1] in operation
                and states[index] in reduced
                and states[index + 1] in operation
            ):
                add(
                    "operation_pause_then_resume",
                    [index - 1, index, index + 1],
                    "medium",
                    "operation evidence appeared before and after an intervening lower-action window",
                )
            if (
                states[index - 1] in operation | passive
                and states[index] in reduced
                and states[index + 1] in operation | passive
            ):
                add(
                    "reduced_engagement_then_return",
                    [index - 1, index, index + 1],
                    "weak",
                    "device-use evidence appeared before and after an intervening lower-engagement window",
                )
        for indices, evidence in posture_shifts:
            add("posture_shift", indices, "weak", evidence)
        return candidates[:limit]

    @staticmethod
    def _observation_scope(
        *,
        session: dict[str, Any],
        video: dict[str, Any],
        quality: dict[str, Any],
        windows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        analyzed = _int(session.get("analyzed_window_count")) or len(windows)
        quality_overall = quality.get(
            "overall_data_sufficiency",
            quality.get("overall", "unknown"),
        )
        if not windows:
            quality_overall = "insufficient_observable_video_evidence"
        return {
            "input_modality": "privacy_filtered_video_text_only",
            "raw_video_included": False,
            "raw_images_included": False,
            "audio_or_asr_included": False,
            "ocr_or_screen_text_included": False,
            "app_names_included": False,
            "questionnaire_or_heart_rate_included": False,
            "exact_timestamps_included": False,
            "temporal_granularity": "relative_stage_and_coarse_window_order",
            "model_input_view": "canonical_ledger_compact",
            "canonical_fact_layer": "ordered_evidence_ledger",
            "derived_views_are_noncanonical": True,
            "coverage": _coverage_phrase(video, analyzed),
            "analyzed_window_count": analyzed,
            "event_window_count": _int(session.get("event_window_count")),
            "valid_observation_duration_bin": session.get(
                "valid_observation_duration_bin",
                session.get("duration_bin", "unknown"),
            ),
            "quality_overall": quality_overall,
        }

    @staticmethod
    def _component_summary(
        *,
        global_features: dict[str, Any],
        quality: dict[str, Any],
        windows: list[dict[str, Any]],
        temporal: dict[str, Any],
    ) -> dict[str, Any]:
        counts = _component_counts(windows)
        total = max(len(windows), 1)
        confirmed = counts["confirmed_hand_device_action"]
        possible = counts["possible_hand_device_action"]
        ambiguous = counts["ambiguous_device_region_motion"]
        repeated_strong = counts["strong_repeated_operation"]
        repeated_medium = counts["medium_repeated_operation"]
        passive = counts["passive_viewing"]
        screen = counts["screen_oriented_viewing"]
        close = counts["close_or_forward_posture"]
        mouth = counts["mouth_or_facial_geometry"]
        eye = counts["reduced_eye_openness_or_closure"]
        motion_confounded = counts["motion_confounded"]
        motion_confounded_context = counts["motion_confounded_device_context"]

        return {
            "device_context": {
                "status": _component_status(
                    quality.get("device_observability")
                    or global_features.get("device_visibility_level")
                ),
                "device_context_source": _device_context_source_summary(windows),
                "device_visibility": quality.get(
                    "device_observability",
                    global_features.get("device_visibility_level", "unknown"),
                ),
                "object_device_visibility": _strongest_quality_gate(
                    windows,
                    "object_device_visibility",
                ),
                "screen_like_visibility": _strongest_quality_gate(
                    windows,
                    "screen_like_visibility",
                ),
                "rectangle_device_visibility": _strongest_quality_gate(
                    windows,
                    "rectangle_device_visibility",
                ),
                "person_device_joint_visibility": _joint_visibility_level(
                    face=quality.get(
                        "face_observability",
                        global_features.get("face_visibility_level"),
                    ),
                    device=quality.get(
                        "device_observability",
                        global_features.get("device_visibility_level"),
                    ),
                ),
                "device_visible_window_count_bin": _count_bin(
                    counts["device_visible"],
                    total,
                ),
            },
            "screen_orientation": {
                "screen_oriented_window_count_bin": _count_bin(screen, total),
                "longest_screen_oriented_episode": _length_bin(
                    _int(temporal.get("longest_passive_screen_streak"))
                ),
                "look_away_return_pattern": _look_away_return_pattern(windows),
                "screen_orientation_evidence": _screen_orientation_evidence(
                    screen, total
                ),
            },
            "hand_device_interaction": {
                "hand_device_spatial_support": _strongest_component_state(
                    windows,
                    "hand_device_spatial_support",
                ),
                "hand_device_spatial_source": _dominant_component_state(
                    windows,
                    "hand_device_spatial_source",
                ),
                "hand_like_activity_near_device": _strongest_component_state(
                    windows,
                    "hand_like_activity_near_device",
                ),
                "hand_like_activity_source": _dominant_component_state(
                    windows,
                    "hand_like_activity_source",
                ),
                "confirmed_hand_device_action_count_bin": _count_bin(
                    confirmed,
                    total,
                ),
                "possible_hand_device_action_count_bin": _count_bin(
                    possible,
                    total,
                ),
                "ambiguous_device_region_motion_count_bin": _count_bin(
                    ambiguous,
                    total,
                ),
                "strongest_interaction_evidence": _strongest_interaction_evidence(
                    confirmed=confirmed,
                    possible=possible,
                    ambiguous=ambiguous,
                    repeated_strong=repeated_strong,
                    repeated_medium=repeated_medium,
                ),
                "evidence_strength": _interaction_strength(
                    confirmed=confirmed,
                    possible=possible,
                    ambiguous=ambiguous,
                    repeated_strong=repeated_strong,
                    repeated_medium=repeated_medium,
                ),
            },
            "operation_rhythm": {
                "repeated_operation_level": _repeated_operation_level(
                    repeated_strong=repeated_strong,
                    repeated_medium=repeated_medium,
                    ambiguous=ambiguous,
                ),
                "operation_burst_count_bin": _count_bin(
                    repeated_strong + repeated_medium,
                    total,
                ),
                "pause_resume_pattern": _pause_resume_pattern(windows),
                "strong_repeated_operation_window_count_bin": _count_bin(
                    repeated_strong,
                    total,
                ),
            },
            "passive_viewing": {
                "passive_viewing_episode_count_bin": _count_bin(passive, total),
                "passive_viewing_with_device_visible": passive > 0,
                "passive_viewing_evidence": _passive_viewing_evidence(passive, total),
            },
            "posture": {
                "close_or_forward_posture_level": _count_bin(close, total),
                "posture_staticness_during_device_use": _posture_staticness(windows),
                "posture_evidence": _posture_evidence(close, total),
            },
            "auxiliary_face_eye_mouth": {
                "eye_state_proxy": _eye_state_summary(eye),
                "mouth_or_facial_geometry_movement": _mouth_state_summary(mouth),
                "interpretation_limit": (
                    "visual-only auxiliary cues; no audio, emotion, or diagnosis is inferred"
                ),
            },
            "quality_and_confounding": {
                "face_visibility": quality.get(
                    "face_observability",
                    global_features.get("face_visibility_level", "unknown"),
                ),
                "hand_visibility": quality.get(
                    "hand_observability",
                    global_features.get("hand_visibility_level", "unknown"),
                ),
                "device_visibility": quality.get(
                    "device_observability",
                    global_features.get("device_visibility_level", "unknown"),
                ),
                "gaze_estimation_quality": quality.get(
                    "gaze_estimation_quality",
                    "proxy_based",
                ),
                "motion_confounding": quality.get(
                    "motion_confounding_level",
                    global_features.get("motion_confounding_level", "unknown"),
                ),
                "motion_confounded_window_count_bin": _count_bin(
                    motion_confounded,
                    total,
                ),
                "motion_confounded_device_context_count_bin": _count_bin(
                    motion_confounded_context,
                    total,
                ),
            },
        }

    @staticmethod
    def _global_summary(
        *,
        session: dict[str, Any],
        video: dict[str, Any],
        quality: dict[str, Any],
        component_summary: dict[str, Any],
        behavior_timeline: list[str],
    ) -> dict[str, Any]:
        hand = _as_dict(component_summary.get("hand_device_interaction"))
        rhythm = _as_dict(component_summary.get("operation_rhythm"))
        passive = _as_dict(component_summary.get("passive_viewing"))
        screen = _as_dict(component_summary.get("screen_orientation"))
        posture = _as_dict(component_summary.get("posture"))
        return {
            "dominant_observed_pattern": _dominant_observed_pattern(
                hand=hand,
                rhythm=rhythm,
                passive=passive,
                screen=screen,
            ),
            "coverage": _coverage_phrase(
                video,
                _int(session.get("analyzed_window_count")),
            ),
            "device_context": _device_context_sentence(component_summary),
            "screen_orientation": screen.get(
                "screen_orientation_evidence",
                "screen-orientation evidence unavailable",
            ),
            "interaction_pattern": hand.get(
                "strongest_interaction_evidence",
                "hand-device interaction evidence unavailable",
            ),
            "operation_pattern": rhythm.get(
                "repeated_operation_level",
                "not_observed",
            ),
            "passive_viewing_pattern": passive.get(
                "passive_viewing_evidence",
                "passive viewing evidence unavailable",
            ),
            "look_away_pattern": screen.get("look_away_return_pattern", "unknown"),
            "posture_pattern": posture.get("posture_evidence", "unknown"),
            "quality_context": (
                f"face {quality.get('face_observability', 'unknown')}, "
                f"hand {quality.get('hand_observability', 'unknown')}, "
                f"device {quality.get('device_observability', 'unknown')}"
            ),
            "timeline_item_count": len(behavior_timeline),
        }

    def _behavior_timeline(
        self,
        *,
        windows: list[dict[str, Any]],
        component_summary: dict[str, Any],
        limit: int,
    ) -> list[str]:
        candidates = [self._window_timeline_sentence(window) for window in windows]
        selected: list[str] = []
        seen: set[tuple[str, str]] = set()

        priority_states = {
            "confirmed_repetitive_interaction_proxy",
            "confirmed_interaction_proxy",
            "possible_repeated_interaction_proxy",
            "possible_interaction_proxy",
            "passive_screen_oriented_proxy",
            "close_posture_passive_screen_proxy",
            "device_oriented_low_action_interval",
            "weak_device_region_motion_proxy",
            "motion_confounded_device_context",
        }
        priority = [
            item
            for item in candidates
            if item["state"] in priority_states and item["sentence"]
        ]
        remainder = [
            item
            for item in candidates
            if item["state"] not in priority_states and item["sentence"]
        ]
        ordered = sorted(
            priority,
            key=lambda item: (
                STAGE_ORDER.get(item["relative_position"], 9),
                item["order"],
            ),
        ) + sorted(
            remainder,
            key=lambda item: (
                STAGE_ORDER.get(item["relative_position"], 9),
                item["order"],
            ),
        )
        for item in ordered:
            key = (item["relative_position"], _sentence_signature(item["sentence"]))
            if key in seen:
                continue
            selected.append(item["sentence"])
            seen.add(key)
            if len(selected) >= limit:
                break

        if not selected:
            selected.append(
                "Across sampled windows: no reliable device-use behavior pattern was visible."
            )
        if len(selected) == 1 and _evidence_strength(component_summary) == "none":
            selected.append(
                "Across sampled windows: available evidence did not show sustained screen-oriented viewing or repeated hand-device operation."
            )
        return selected[:limit]

    @staticmethod
    def _window_timeline_sentence(window: dict[str, Any]) -> dict[str, Any]:
        stage = _stage(window.get("relative_position"))
        components = _as_dict(window.get("component_states"))
        quality = _as_dict(window.get("quality_gates"))
        local = _as_dict(window.get("local_proxy_counts"))
        state = str(window.get("dominant_behavior_state", ""))
        parts: list[str] = []

        hand_level = str(quality.get("hand_visibility", "unknown"))
        device_level = str(quality.get("device_visibility", "unknown"))
        rhythm = str(components.get("interaction_rhythm", ""))
        posture = str(components.get("posture_state", ""))
        screen = str(components.get("screen_orientation", ""))

        if state == "confirmed_repetitive_interaction_proxy":
            parts.append(
                "visible hand evidence, device-region spatial support, and local motion co-occurred with repeated touch-like actions"
            )
        elif state == "confirmed_interaction_proxy":
            parts.append(
                "visible hand evidence spatially near the device supported hand-device action"
            )
        elif state == "possible_repeated_interaction_proxy":
            parts.append(
                "partial hand-device spatial support and repeated local motion suggested possible repeated operation"
            )
        elif state == "possible_interaction_proxy":
            parts.append(
                "partial hand-device spatial support suggested possible device operation"
            )
        elif state == "weak_device_region_motion_proxy":
            if components.get("hand_like_activity_near_device") in {
                "medium",
                "high",
                "very_high",
            }:
                parts.append(
                    "hand-like local activity appeared near the device region, but visible hand support was limited"
                )
            else:
                parts.append(
                    "repeated motion appeared near the device region, but hand support was limited or absent"
                )
        elif state == "motion_confounded_device_context":
            parts.append(
                "device-region activity was present, but broad motion made the local-motion cue unreliable"
            )
        elif state in {
            "passive_screen_oriented_proxy",
            "close_posture_passive_screen_proxy",
        }:
            parts.append(
                "screen-oriented viewing continued while clear hand-device action was limited"
            )
        elif state == "device_oriented_low_action_interval":
            parts.append(
                "device-oriented context appeared with limited clear hand action, but temporal or hand observability was not sufficient for a passive-viewing claim"
            )
        elif state == "device_visible_no_confirmed_engagement":
            parts.append("the device was visible, with no clear hand-device action")
        elif state == "quality_limited_unobservable":
            parts.append("visual quality limited reliable behavior observation")
        else:
            parts.append("no clear device-use behavior pattern was visible")

        if posture.startswith("close"):
            parts.append(
                "close or forward posture appeared during the device-visible window"
            )
        elif posture == "visible_not_close_proxy":
            parts.append("face was visible without a strong close-screen posture")

        if screen in {
            "sustained_screen_orientation_proxy",
            "stable_screen_context_without_gaze_claim",
        }:
            parts.append(
                "head/face context was consistent with device-oriented viewing"
            )
        elif screen == "screen_orientation_motion_confounded":
            parts.append("screen-orientation evidence was motion-confounded")

        eye = components.get("eye_fatigue_proxy")
        if eye in {"repeated_low_eye_openness_proxy", "weak_eye_openness_change_proxy"}:
            parts.append("eye-openness proxy changed in sampled frames")

        if _int(local.get("facial_action_proxy_count")) > 0:
            parts.append(
                "mouth or facial-geometry movement appeared as an auxiliary visual cue"
            )

        uncertainty = _timeline_uncertainty(
            hand_level=hand_level,
            device_level=device_level,
            rhythm=rhythm,
            quality=quality,
            components=components,
        )
        sentence = f"{stage}: " + "; ".join(parts)
        if uncertainty:
            sentence += f"; {uncertainty}"
        return {
            "order": _int(window.get("window_order")),
            "relative_position": str(window.get("relative_position", "")),
            "state": state,
            "sentence": sentence + ".",
        }

    @staticmethod
    def _episode_summary(
        *,
        windows: list[dict[str, Any]],
        stateful: dict[str, Any],
        component_summary: dict[str, Any],
        limit: int,
    ) -> list[dict[str, Any]]:
        episodes: list[dict[str, Any]] = []
        hand = _as_dict(component_summary.get("hand_device_interaction"))
        rhythm = _as_dict(component_summary.get("operation_rhythm"))
        passive = _as_dict(component_summary.get("passive_viewing"))
        posture = _as_dict(component_summary.get("posture"))
        auxiliary = _as_dict(component_summary.get("auxiliary_face_eye_mouth"))

        if hand.get("evidence_strength") in {"strong", "medium"}:
            episodes.append(
                {
                    "episode_type": "repeated_operation_episode",
                    "strength": hand.get("evidence_strength"),
                    "stage": _stage_span(
                        windows,
                        {
                            "confirmed_repetitive_interaction_proxy",
                            "confirmed_interaction_proxy",
                            "possible_repeated_interaction_proxy",
                        },
                    ),
                    "evidence": hand.get("strongest_interaction_evidence"),
                    "quality": _quality_phrase(component_summary),
                }
            )
        elif hand.get("evidence_strength") == "weak":
            episodes.append(
                {
                    "episode_type": "ambiguous_device_region_motion_episode",
                    "strength": "weak",
                    "stage": _stage_span(windows, {"weak_device_region_motion_proxy"}),
                    "evidence": hand.get("strongest_interaction_evidence"),
                    "quality": _quality_phrase(component_summary),
                }
            )

        if _component_counts(windows)["motion_confounded_device_context"] >= 1:
            episodes.append(
                {
                    "episode_type": "motion_confounded_device_context_episode",
                    "strength": "quality_limitation",
                    "stage": _stage_span(windows, {"motion_confounded_device_context"}),
                    "evidence": "device-region activity was observed but broad motion made local-motion interpretation unreliable",
                    "quality": _quality_phrase(component_summary),
                }
            )

        if passive.get("passive_viewing_with_device_visible"):
            episodes.append(
                {
                    "episode_type": "passive_viewing_episode",
                    "strength": "medium"
                    if passive.get("passive_viewing_episode_count_bin")
                    in {"several", "many"}
                    else "weak",
                    "stage": _stage_span(
                        windows,
                        {
                            "passive_screen_oriented_proxy",
                            "close_posture_passive_screen_proxy",
                        },
                    ),
                    "evidence": passive.get("passive_viewing_evidence"),
                    "quality": _quality_phrase(component_summary),
                }
            )

        if rhythm.get("pause_resume_pattern") == "observed":
            episodes.append(
                {
                    "episode_type": "look_away_return_or_pause_resume_episode",
                    "strength": "weak",
                    "stage": "across_sampled_windows",
                    "evidence": "device-use behavior showed separated active windows with lower-action intervals between them",
                    "quality": _quality_phrase(component_summary),
                }
            )

        if posture.get("close_or_forward_posture_level") in {"several", "many"}:
            episodes.append(
                {
                    "episode_type": "close_or_forward_posture_episode",
                    "strength": "weak",
                    "stage": _stage_span(
                        windows,
                        {"close_posture_passive_screen_proxy"},
                        component_prefix=("posture_state", "close"),
                    ),
                    "evidence": posture.get("posture_evidence"),
                    "quality": _quality_phrase(component_summary),
                }
            )

        if auxiliary.get("mouth_or_facial_geometry_movement") != "not_observed":
            episodes.append(
                {
                    "episode_type": "auxiliary_mouth_or_facial_geometry_episode",
                    "strength": "weak",
                    "stage": _stage_span_with_facial_cue(windows),
                    "evidence": "mouth or facial-geometry movement appeared as an auxiliary visual cue",
                    "quality": "visual-only cue; no audio or emotion inference",
                }
            )

        if not episodes:
            episodes.append(
                {
                    "episode_type": "low_observed_behavior_episode",
                    "strength": "counter_evidence",
                    "stage": "across_sampled_windows",
                    "evidence": "available sampled windows did not show repeated hand-device operation or sustained passive viewing",
                    "quality": _quality_phrase(component_summary),
                }
            )
        selected = episodes[:limit]
        for index, episode in enumerate(selected, start=1):
            episode["evidence_id"] = f"E{index:02d}"
            episode["claim_level"] = "derived_episode"
            episode["supporting_evidence_ids"] = _episode_supporting_evidence_ids(
                str(episode.get("episode_type", "")),
                windows,
            )
        return selected

    @staticmethod
    def _v3_evidence_balance(
        *,
        windows: list[dict[str, Any]],
        ledger: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
        episodes: list[dict[str, Any]],
        component_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """Separate supporting patterns, counterevidence, and limitations."""

        positive: list[dict[str, Any]] = []
        for episode in episodes:
            if episode.get("strength") not in {"medium", "strong"}:
                continue
            positive.append(
                {
                    "claim": episode.get("episode_type"),
                    "strength": episode.get("strength"),
                    "supporting_evidence_ids": [
                        episode.get("evidence_id"),
                        *_as_list(episode.get("supporting_evidence_ids")),
                    ],
                }
            )
        for transition in transitions:
            if transition.get("strength") != "medium":
                continue
            positive.append(
                {
                    "claim": transition.get("transition_type"),
                    "strength": transition.get("strength"),
                    "supporting_evidence_ids": [
                        transition.get("evidence_id"),
                        *_as_list(transition.get("supporting_evidence_ids")),
                    ],
                }
            )

        counts = _component_counts(windows)
        usable_window_ids = [
            item["evidence_id"]
            for item, window in zip(ledger, windows, strict=False)
            if _as_dict(window.get("quality_gates")).get("state_confidence")
            in {"medium", "high"}
        ]
        counterevidence: list[dict[str, Any]] = []
        if counts["confirmed_hand_device_action"] == 0:
            counterevidence.append(
                {
                    "claim": "no confirmed hand-device action was observed",
                    "supporting_evidence_ids": usable_window_ids[:6],
                }
            )
        if counts["strong_repeated_operation"] == 0:
            counterevidence.append(
                {
                    "claim": "no strong repeated-operation window was observed",
                    "supporting_evidence_ids": usable_window_ids[:6],
                }
            )
        if counts["passive_viewing"] == 0:
            counterevidence.append(
                {
                    "claim": "no sustained passive-viewing window was observed",
                    "supporting_evidence_ids": usable_window_ids[:6],
                }
            )
        operation_stages = {
            str(window.get("relative_position"))
            for window in windows
            if str(window.get("dominant_behavior_state", ""))
            in {
                "confirmed_repetitive_interaction_proxy",
                "confirmed_interaction_proxy",
                "possible_repeated_interaction_proxy",
                "possible_interaction_proxy",
            }
        }
        if len(operation_stages) <= 1:
            counterevidence.append(
                {
                    "claim": "hand-device operation did not recur across multiple relative stages",
                    "supporting_evidence_ids": usable_window_ids[:6],
                }
            )

        quality_limitations: list[dict[str, Any]] = []
        for item in ledger:
            limitations = _as_list(item.get("limitations"))
            if limitations:
                quality_limitations.append(
                    {
                        "evidence_id": item.get("evidence_id"),
                        "limitations": limitations,
                    }
                )

        hand = _as_dict(component_summary.get("hand_device_interaction"))
        return {
            "positive_evidence": positive[:6],
            "counterevidence": counterevidence[:4],
            "quality_limitations": quality_limitations[:6],
            "interpretation_policy": [
                "positive evidence must be interpreted together with counterevidence and quality limitations",
                "weak context must not dominate the risk level",
                "absence is meaningful only when the relevant region was observable",
                "the strongest hand-device evidence in this package is "
                + str(hand.get("evidence_strength", "none")),
            ],
        }

    @staticmethod
    def _reliability_note(
        *,
        quality: dict[str, Any],
        component_summary: dict[str, Any],
        windows: list[dict[str, Any]],
    ) -> list[str]:
        notes: list[str] = []
        hand = _as_dict(component_summary.get("quality_and_confounding")).get(
            "hand_visibility",
            quality.get("hand_observability", "unknown"),
        )
        face = _as_dict(component_summary.get("quality_and_confounding")).get(
            "face_visibility",
            quality.get("face_observability", "unknown"),
        )
        device = _as_dict(component_summary.get("quality_and_confounding")).get(
            "device_visibility",
            quality.get("device_observability", "unknown"),
        )
        motion = _as_dict(component_summary.get("quality_and_confounding")).get(
            "motion_confounding",
            quality.get("motion_confounding_level", "unknown"),
        )
        hand_summary = _as_dict(component_summary.get("hand_device_interaction"))
        spatial_support = hand_summary.get("hand_device_spatial_support")
        auxiliary = _as_dict(component_summary.get("auxiliary_face_eye_mouth"))

        if hand in {"none", "low"} and hand_summary.get("evidence_strength") in {
            "weak",
            "medium",
        }:
            notes.append(
                "Hand visibility was limited, so motion near the device should not be treated as exact touch confirmation."
            )
        elif hand == "medium":
            notes.append(
                "Hand visibility was medium, so hand-device operation evidence is usable but not exact touch confirmation."
            )
        if hand_summary.get("evidence_strength") in {"medium", "strong"}:
            if spatial_support in {"medium", "high", "very_high"}:
                notes.append(
                    "Hand-device spatial support contributed to interaction evidence, but exact touch coordinates are not retained."
                )
            elif spatial_support in {"none", "low", "not_computed"}:
                notes.append(
                    "Hand-device spatial support was limited, so interaction evidence should be treated cautiously."
                )
        if hand_summary.get("hand_like_activity_near_device") in {
            "medium",
            "high",
            "very_high",
        }:
            notes.append(
                "Hand-like activity near the device is a fallback visual cue and should not be treated as confirmed touch input."
            )
        if face in {"none", "low"}:
            notes.append(
                "Face visibility was limited, so head, eye, and mouth observations are sparse."
            )
        if device in {"none", "low"}:
            notes.append(
                "Device visibility was limited, so device-use behavior may be under-observed."
            )
        if motion in {"elevated", "high"}:
            notes.append(
                "Broad frame motion may confound posture or device-region motion evidence."
            )
        source = _as_dict(component_summary.get("device_context")).get(
            "device_context_source",
            "",
        )
        if "object_detector" in str(source):
            notes.append(
                "Local object detection contributed to device-context visibility, but only coarse categorical summaries are retained."
            )
        if "rectangle_device_region" in str(source):
            notes.append(
                "Local rectangular device-region cues contributed to device context, but rectangles and coordinates are not retained."
            )
        if auxiliary.get("mouth_or_facial_geometry_movement") != "not_observed":
            notes.append(
                "Mouth and facial-geometry movement are visual-only auxiliary cues and should not be interpreted as speech or emotion."
            )
        if len(windows) <= 2:
            notes.append(
                "Very few sampled windows were usable, so risk screening confidence should be low."
            )
        notes.append(
            "No audio, ASR, OCR, app names, questionnaire answers, heart-rate values, raw images, or exact timestamps are included."
        )
        return _dedupe(notes)[:5]

    @staticmethod
    def _internal_debug(
        *,
        global_features: dict[str, Any],
        stateful: dict[str, Any],
        windows: list[dict[str, Any]],
        event_windows: list[Any],
        component_summary: dict[str, Any],
    ) -> dict[str, Any]:
        state_counts = Counter(
            str(window.get("dominant_behavior_state"))
            for window in windows
            if isinstance(window, dict)
        )
        return {
            "source_proxy_layer": "privte_preprocessor_v2_window_states",
            "window_count": len(windows),
            "event_window_count": len(event_windows),
            "dominant_window_state_counts": dict(state_counts),
            "component_counts": dict(_component_counts(windows)),
            "state_space_summary": _as_dict(stateful.get("state_space_summary")),
            "global_proxy_counts": {
                "confirmed_interaction_window_count": _int(
                    global_features.get("confirmed_interaction_window_count")
                ),
                "possible_interaction_window_count": _int(
                    global_features.get("possible_interaction_window_count")
                ),
                "device_region_motion_window_count": _int(
                    global_features.get("device_region_motion_window_count")
                ),
                "strong_repetitive_proxy_window_count": _int(
                    global_features.get("strong_repetitive_proxy_window_count")
                ),
            },
            "llm_facing_fields": [
                "observation_scope",
                "global_summary",
                "component_summary",
                "ordered_evidence_ledger",
                "transition_candidates",
                "behavior_timeline",
                "episode_summary",
                "evidence_balance",
                "reliability_note",
            ],
            "llm_facing_evidence_strength": _evidence_strength(component_summary),
        }


def _window_evidence_role(state: str) -> str:
    if state in {
        "confirmed_repetitive_interaction_proxy",
        "confirmed_interaction_proxy",
        "possible_repeated_interaction_proxy",
        "possible_interaction_proxy",
        "passive_screen_oriented_proxy",
        "close_posture_passive_screen_proxy",
    }:
        return "positive_behavior_evidence"
    if state in {"motion_confounded_device_context", "quality_limited_unobservable"}:
        return "quality_limitation"
    if state in {
        "device_visible_no_confirmed_engagement",
        "no_relevant_device_behavior_observed",
    }:
        return "counterevidence_when_observable"
    return "weak_context"


def _public_screen_orientation(value: Any) -> str:
    mapping = {
        "sustained_screen_orientation_proxy": "toward_device",
        "stable_screen_context_without_gaze_claim": "toward_device_context_only",
        "screen_orientation_motion_confounded": "motion_confounded",
        "screen_orientation_not_reliably_estimable": "not_reliably_observed",
    }
    return mapping.get(str(value), "not_reliably_observed")


def _public_posture(value: Any) -> str:
    text = str(value)
    if "motion_confounded" in text:
        return "motion_confounded"
    if text.startswith("close") or "forward" in text or "head_down" in text:
        return "close_or_forward"
    if text == "visible_not_close_proxy":
        return "visible_not_close"
    return "unknown"


def _public_operation_rhythm(value: Any) -> str:
    mapping = {
        "sustained_repetitive_interaction_proxy": "repeated_operation",
        "repeated_local_bursts_near_device": "repeated_local_activity",
        "device_region_repeated_motion_without_confirmed_hand": "ambiguous_repeated_device_region_motion",
        "motion_confounded_device_region_activity": "motion_confounded_activity",
        "isolated_interaction_proxy": "isolated_possible_operation",
        "no_repetitive_interaction_proxy": "not_observed",
    }
    return mapping.get(str(value), "not_observed")


def _public_eye_state(value: Any) -> str:
    mapping = {
        "repeated_low_eye_openness_proxy": "reduced_openness_observed",
        "weak_eye_openness_change_proxy": "openness_change_observed",
        "no_eye_fatigue_proxy_observed": "no_change_observed",
    }
    return mapping.get(str(value), "not_reliably_observed")


def _window_limitations(
    components: dict[str, Any],
    quality: dict[str, Any],
) -> list[str]:
    limitations: list[str] = []
    if quality.get("hand_visibility") in {"none", "low"}:
        limitations.append("hand visibility limited interaction interpretation")
    if quality.get("device_visibility") in {"none", "low"}:
        limitations.append("device visibility limited device-use interpretation")
    if quality.get("face_visibility") in {"none", "low"}:
        limitations.append("face visibility limited orientation interpretation")
    if components.get("motion_confounding") in {"elevated", "high"}:
        limitations.append("broad motion confounded local behavior cues")
    if components.get("multi_person_context") == "possible_interference":
        limitations.append("possible multi-person interference")
    return limitations[:3]


def _ledger_stage_span(ledger: list[dict[str, Any]], indices: list[int]) -> str:
    stages = [str(ledger[index].get("stage", "unknown")) for index in indices]
    return "_to_".join(_dedupe(stages))


def _episode_supporting_evidence_ids(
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
            "quality_limited_unobservable",
        },
    }
    target_states = states_by_episode.get(episode_type, set())
    ids: list[str] = []
    for index, window in enumerate(windows, start=1):
        state = str(window.get("dominant_behavior_state", ""))
        local = _as_dict(window.get("local_proxy_counts"))
        if state in target_states or (
            episode_type == "auxiliary_mouth_or_facial_geometry_episode"
            and _int(local.get("facial_action_proxy_count")) > 0
        ):
            ids.append(f"W{index:02d}")
    return ids[:8]


def _component_counts(windows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for window in windows:
        components = _as_dict(window.get("component_states"))
        quality = _as_dict(window.get("quality_gates"))
        local = _as_dict(window.get("local_proxy_counts"))
        state = str(window.get("dominant_behavior_state", ""))
        rhythm = str(components.get("interaction_rhythm", ""))
        hand_strength = str(components.get("hand_device_evidence_strength", "none"))
        hand = quality.get("hand_visibility")
        device = quality.get("device_visibility")

        if device in VISIBLE_LEVELS:
            counts["device_visible"] += 1
        if components.get("screen_orientation") in {
            "sustained_screen_orientation_proxy",
            "stable_screen_context_without_gaze_claim",
        }:
            counts["screen_oriented_viewing"] += 1
        if state in {
            "passive_screen_oriented_proxy",
            "close_posture_passive_screen_proxy",
        }:
            counts["passive_viewing"] += 1
        if hand_strength == "strong" or state in {
            "confirmed_repetitive_interaction_proxy",
            "confirmed_interaction_proxy",
        }:
            counts["confirmed_hand_device_action"] += 1
        if hand_strength == "medium" or state in {
            "possible_repeated_interaction_proxy",
            "possible_interaction_proxy",
        }:
            counts["possible_hand_device_action"] += 1
        if state == "weak_device_region_motion_proxy":
            counts["ambiguous_device_region_motion"] += 1
        if state == "motion_confounded_device_context":
            counts["motion_confounded_device_context"] += 1
        if (
            hand_strength == "strong"
            and state == "confirmed_repetitive_interaction_proxy"
            and hand in USABLE_LEVELS
            and device in USABLE_LEVELS
        ):
            counts["strong_repeated_operation"] += 1
        if (
            hand_strength in {"medium", "strong"}
            and rhythm
            in {
                "sustained_repetitive_interaction_proxy",
                "repeated_local_bursts_near_device",
            }
            and hand in VISIBLE_LEVELS
        ):
            counts["medium_repeated_operation"] += 1
        if rhythm == "device_region_repeated_motion_without_confirmed_hand":
            counts["ambiguous_repeated_motion"] += 1
        if str(components.get("posture_state", "")).startswith("close"):
            counts["close_or_forward_posture"] += 1
        if components.get("eye_fatigue_proxy") in {
            "repeated_low_eye_openness_proxy",
            "weak_eye_openness_change_proxy",
        }:
            counts["reduced_eye_openness_or_closure"] += 1
        if _int(local.get("facial_action_proxy_count")) > 0:
            counts["mouth_or_facial_geometry"] += 1
        if components.get("motion_confounding") in {"elevated", "high"}:
            counts["motion_confounded"] += 1
        if quality.get("state_confidence") == "low":
            counts["low_confidence"] += 1
    return counts


def _coverage_phrase(video: dict[str, Any], analyzed: int) -> str:
    coverage_counts = _as_dict(video.get("coverage_relative_position_counts"))
    if analyzed <= 0:
        return "no readable sampled coverage"
    if analyzed <= 2:
        return "very limited sampled coverage"
    if all(_int(coverage_counts.get(pos)) > 0 for pos in ("early", "middle", "late")):
        return "balanced early/middle/late sampled coverage"
    return "partial early/middle/late sampled coverage"


def _component_status(value: Any) -> str:
    if value in USABLE_LEVELS:
        return "usable"
    if value == "low":
        return "limited"
    if value == "none":
        return "not_observed"
    return "unknown"


def _joint_visibility_level(*, face: Any, device: Any) -> str:
    if face in USABLE_LEVELS and device in USABLE_LEVELS:
        return "high"
    if face in VISIBLE_LEVELS and device in VISIBLE_LEVELS:
        return "medium"
    if face in VISIBLE_LEVELS or device in VISIBLE_LEVELS:
        return "low"
    return "none"


def _count_bin(count: int, total: int) -> str:
    if count <= 0:
        return "none"
    ratio = count / max(total, 1)
    if count == 1 and ratio < 0.25:
        return "one"
    if ratio < 0.34:
        return "few"
    if ratio < 0.67:
        return "several"
    return "many"


def _length_bin(length: int) -> str:
    if length <= 0:
        return "none"
    if length == 1:
        return "short"
    if length <= 3:
        return "medium"
    return "long"


def _look_away_return_pattern(windows: list[dict[str, Any]]) -> str:
    states = [str(window.get("dominant_behavior_state")) for window in windows]
    active = {
        "confirmed_repetitive_interaction_proxy",
        "confirmed_interaction_proxy",
        "possible_repeated_interaction_proxy",
        "possible_interaction_proxy",
        "passive_screen_oriented_proxy",
        "close_posture_passive_screen_proxy",
    }
    low = {
        "device_visible_no_confirmed_engagement",
        "no_relevant_device_behavior_observed",
    }
    for index in range(1, len(states) - 1):
        if (
            states[index - 1] in active
            and states[index] in low
            and states[index + 1] in active
        ):
            return "brief_look_away_or_reduced_engagement_then_return"
    return "not_clearly_observed"


def _pause_resume_pattern(windows: list[dict[str, Any]]) -> str:
    states = [str(window.get("dominant_behavior_state")) for window in windows]
    operation = {
        "confirmed_repetitive_interaction_proxy",
        "confirmed_interaction_proxy",
        "possible_repeated_interaction_proxy",
        "possible_interaction_proxy",
    }
    non_operation = {
        "passive_screen_oriented_proxy",
        "close_posture_passive_screen_proxy",
        "device_visible_no_confirmed_engagement",
    }
    for index in range(1, len(states) - 1):
        if (
            states[index - 1] in operation
            and states[index] in non_operation
            and states[index + 1] in operation
        ):
            return "observed"
    return "not_clearly_observed"


def _screen_orientation_evidence(count: int, total: int) -> str:
    level = _count_bin(count, total)
    if level in {"many", "several"}:
        return (
            "screen-oriented head/face context appeared across multiple sampled windows"
        )
    if level in {"one", "few"}:
        return "screen-oriented head/face context appeared in a small number of sampled windows"
    return "screen-oriented viewing was not clearly observed in sampled windows"


def _strongest_interaction_evidence(
    *,
    confirmed: int,
    possible: int,
    ambiguous: int,
    repeated_strong: int,
    repeated_medium: int,
) -> str:
    if repeated_strong >= 1:
        return "visible hand near device with repeated local touch-like motion"
    if confirmed >= 1:
        return "visible hand near device supported hand-device action"
    if ambiguous >= possible and ambiguous >= 1:
        return "device-region motion appeared without reliable visible hand support"
    if repeated_medium >= 1 or possible >= 1:
        return "partial hand evidence near device with local motion suggested possible operation"
    return "no clear hand-device operation evidence observed"


def _interaction_strength(
    *,
    confirmed: int,
    possible: int,
    ambiguous: int,
    repeated_strong: int,
    repeated_medium: int,
) -> str:
    if repeated_strong >= 2 or (repeated_strong >= 1 and confirmed >= 2):
        return "strong"
    if repeated_strong >= 1 or repeated_medium >= 2 or confirmed >= 1:
        return "medium"
    if possible >= 1 or ambiguous >= 1:
        return "weak"
    return "none"


def _repeated_operation_level(
    *,
    repeated_strong: int,
    repeated_medium: int,
    ambiguous: int,
) -> str:
    if repeated_strong >= 2:
        return "high"
    if repeated_strong == 1 or repeated_medium >= 2:
        return "medium_high"
    if repeated_medium == 1:
        return "medium"
    if ambiguous >= 1:
        return "weak_ambiguous"
    return "not_observed"


def _passive_viewing_evidence(count: int, total: int) -> str:
    level = _count_bin(count, total)
    if level in {"many", "several"}:
        return (
            "passive screen-oriented viewing appeared across multiple sampled windows"
        )
    if level in {"one", "few"}:
        return "passive screen-oriented viewing appeared in a small number of sampled windows"
    return "passive screen-oriented viewing was not clearly observed"


def _posture_evidence(count: int, total: int) -> str:
    level = _count_bin(count, total)
    if level in {"many", "several"}:
        return "close or forward posture recurred during device-visible windows"
    if level in {"one", "few"}:
        return "close or forward posture appeared in a small number of sampled windows"
    return "close or forward posture was not a dominant observation"


def _posture_staticness(windows: list[dict[str, Any]]) -> str:
    close = 0
    device = 0
    for window in windows:
        components = _as_dict(window.get("component_states"))
        quality = _as_dict(window.get("quality_gates"))
        if quality.get("device_visibility") in VISIBLE_LEVELS:
            device += 1
        if str(components.get("posture_state", "")).startswith("close"):
            close += 1
    if device <= 0:
        return "not_estimable"
    return _count_bin(close, device)


def _eye_state_summary(count: int) -> str:
    if count <= 0:
        return "mostly_stable_or_not_observed"
    if count == 1:
        return "one_reduced_openness_or_eye_closure_proxy_window"
    return "multiple_reduced_openness_or_eye_closure_proxy_windows"


def _mouth_state_summary(count: int) -> str:
    if count <= 0:
        return "not_observed"
    if count == 1:
        return "observed_once"
    return "observed_multiple_times"


def _dominant_observed_pattern(
    *,
    hand: dict[str, Any],
    rhythm: dict[str, Any],
    passive: dict[str, Any],
    screen: dict[str, Any],
) -> str:
    strength = hand.get("evidence_strength")
    repeated = rhythm.get("repeated_operation_level")
    passive_seen = passive.get("passive_viewing_with_device_visible")
    screen_level = screen.get("screen_oriented_window_count_bin")
    if strength == "strong":
        return "sustained device-oriented viewing with strong repeated hand-device operation evidence"
    if strength == "medium" and passive_seen:
        return "device-oriented viewing with repeated or possible hand-device operation episodes"
    if strength == "medium":
        return "possible hand-device operation with usable visual support"
    if repeated == "weak_ambiguous":
        return "ambiguous device-region motion with limited hand support"
    if passive_seen or screen_level in {"several", "many"}:
        return "focused or passive device-oriented viewing"
    return "limited observable device-use behavior"


def _device_context_sentence(component_summary: dict[str, Any]) -> str:
    device = _as_dict(component_summary.get("device_context"))
    source = device.get("device_context_source", "unknown_source")
    return (
        "device or screen-like region visibility was "
        f"{device.get('device_visibility', 'unknown')}; "
        "person-device joint visibility was "
        f"{device.get('person_device_joint_visibility', 'unknown')}; "
        f"context source was {source}"
    )


def _device_context_source_summary(windows: list[dict[str, Any]]) -> str:
    counts: Counter[str] = Counter()
    for window in windows:
        components = _as_dict(window.get("component_states"))
        source = str(components.get("device_detector_source", "not_computed"))
        if source in {"not_computed", "no_device_context_detected"}:
            continue
        counts[source] += 1
    if not counts:
        return "no_device_context_detected"
    source_names: set[str] = set()
    for source in counts:
        if "object_detector" in source:
            source_names.add("object_detector")
        if "rectangle_device_region" in source:
            source_names.add("rectangle_device_region")
        if "screen_like_heuristic" in source:
            source_names.add("screen_like_heuristic")
    if len(source_names) >= 2:
        return "mixed_" + "_and_".join(
            source
            for source in (
                "object_detector",
                "rectangle_device_region",
                "screen_like_heuristic",
            )
            if source in source_names
        )
    primary = counts.most_common(1)[0][0]
    return primary


def _dominant_quality_gate(windows: list[dict[str, Any]], field: str) -> str:
    counts: Counter[str] = Counter()
    for window in windows:
        value = str(_as_dict(window.get("quality_gates")).get(field, "not_computed"))
        counts[value] += 1
    if not counts:
        return "not_computed"
    return counts.most_common(1)[0][0]


def _strongest_quality_gate(windows: list[dict[str, Any]], field: str) -> str:
    priority = {
        "very_high": 5,
        "high": 4,
        "medium": 3,
        "low": 2,
        "none": 1,
        "not_computed": 0,
    }
    values = [
        str(_as_dict(window.get("quality_gates")).get(field, "not_computed"))
        for window in windows
    ]
    if not values:
        return "not_computed"
    return max(values, key=lambda value: priority.get(value, 0))


def _strongest_component_state(windows: list[dict[str, Any]], field: str) -> str:
    priority = {
        "very_high": 5,
        "high": 4,
        "medium": 3,
        "low": 2,
        "none": 1,
        "not_computed": 0,
    }
    values = [
        str(_as_dict(window.get("component_states")).get(field, "not_computed"))
        for window in windows
    ]
    if not values:
        return "not_computed"
    return max(values, key=lambda value: priority.get(value, 0))


def _dominant_component_state(windows: list[dict[str, Any]], field: str) -> str:
    values = [
        str(_as_dict(window.get("component_states")).get(field, "not_computed"))
        for window in windows
        if _as_dict(window.get("component_states")).get(field)
        not in {None, "none", "not_computed"}
    ]
    if not values:
        return "not_computed"
    return Counter(values).most_common(1)[0][0]


def _evidence_strength(component_summary: dict[str, Any]) -> str:
    return str(
        _as_dict(component_summary.get("hand_device_interaction")).get(
            "evidence_strength",
            "none",
        )
    )


def _timeline_uncertainty(
    *,
    hand_level: str,
    device_level: str,
    rhythm: str,
    quality: dict[str, Any],
    components: dict[str, Any],
) -> str:
    reasons: list[str] = []
    if hand_level in {"none", "low"} and rhythm in {
        "sustained_repetitive_interaction_proxy",
        "repeated_local_bursts_near_device",
        "device_region_repeated_motion_without_confirmed_hand",
    }:
        reasons.append("hand visibility was limited")
    if device_level in {"none", "low"}:
        reasons.append("device visibility was limited")
    if components.get("motion_confounding") in {"elevated", "high"}:
        reasons.append("motion may affect posture or local-motion interpretation")
    if quality.get("face_mesh_visibility") in {"none", "low"} and (
        components.get("eye_fatigue_proxy")
        in {"repeated_low_eye_openness_proxy", "weak_eye_openness_change_proxy"}
    ):
        reasons.append("face-mesh cues were sparse")
    return "; ".join(reasons[:2])


def _window_observability(
    quality: dict[str, Any], components: dict[str, Any]
) -> str:
    """Return a public coarse observability state for one canonical window."""

    confidence = str(quality.get("state_confidence", "low"))
    device = str(quality.get("device_visibility", "none"))
    motion = str(components.get("motion_confounding", "unknown"))
    if confidence == "low" or device in {"none", "not_computed"}:
        return "limited"
    if motion in {"elevated", "high"}:
        return "usable_with_motion_limitation"
    if confidence == "high" and device in {"high", "very_high"}:
        return "high"
    return "usable"


def _structured_claim(
    typed_claim: str,
    *,
    observability: str,
    confidence: str,
) -> dict[str, Any]:
    """Attach provenance to a legacy key=value claim without exposing debug data."""

    key, separator, value = typed_claim.partition("=")
    if not separator:
        key, value = "observation", typed_claim
    source_map = {
        "device_visibility": ["device_context"],
        "screen_orientation": ["face_head_orientation", "device_context"],
        "posture": ["face_geometry", "motion_confounding"],
        "hand_device_strength": [
            "hand_visibility",
            "device_context",
            "hand_device_spatial_relation",
            "local_temporal_motion",
        ],
        "hand_device_spatial_support": [
            "hand_landmarks",
            "device_region",
        ],
        "operation_rhythm": ["local_temporal_motion", "hand_device_evidence"],
        "hand_like_activity_near_device": [
            "device_region_local_motion",
            "motion_confounding",
        ],
        "auxiliary_eye_openness": ["face_landmarks"],
        "auxiliary_mouth_or_facial_geometry": ["face_landmarks"],
    }
    return {
        "name": key,
        "value": value,
        "claim_level": "canonical_observation",
        "source_components": source_map.get(key, ["derived_local_component"]),
        "observability": observability,
        "confidence": confidence,
    }


def _stage_span(
    windows: list[dict[str, Any]],
    states: set[str],
    component_prefix: tuple[str, str] | None = None,
) -> str:
    stages: list[str] = []
    for window in windows:
        include = str(window.get("dominant_behavior_state")) in states
        if component_prefix:
            field, prefix = component_prefix
            include = str(
                _as_dict(window.get("component_states")).get(field, "")
            ).startswith(prefix)
        if include:
            stages.append(str(window.get("relative_position")))
    return _stage_list_phrase(stages)


def _stage_span_with_facial_cue(windows: list[dict[str, Any]]) -> str:
    stages = [
        str(window.get("relative_position"))
        for window in windows
        if _int(
            _as_dict(window.get("local_proxy_counts")).get("facial_action_proxy_count")
        )
        > 0
    ]
    return _stage_list_phrase(stages)


def _stage_list_phrase(stages: list[str]) -> str:
    ordered = []
    for stage in ("early", "middle", "late"):
        if stage in stages:
            ordered.append(stage)
    if not ordered:
        return "across_sampled_windows"
    if len(ordered) == 1:
        return ordered[0]
    return "_".join(ordered)


def _quality_phrase(component_summary: dict[str, Any]) -> str:
    quality = _as_dict(component_summary.get("quality_and_confounding"))
    return (
        f"hand {quality.get('hand_visibility', 'unknown')}, "
        f"device {quality.get('device_visibility', 'unknown')}, "
        f"motion confounding {quality.get('motion_confounding', 'unknown')}"
    )


def _stage(value: Any) -> str:
    return {
        "early": "Early",
        "middle": "Middle",
        "late": "Late",
    }.get(str(value), "Across sampled windows")


def _sentence_signature(sentence: str) -> str:
    text = sentence.lower()
    for prefix in ("early: ", "middle: ", "late: ", "across sampled windows: "):
        text = text.replace(prefix, "")
    return text[:140]


def _sorted_windows(windows: list[Any]) -> list[dict[str, Any]]:
    return sorted(
        [item for item in windows if isinstance(item, dict)],
        key=lambda item: _int(item.get("window_order")),
    )


def _dedupe(values: list[str]) -> list[str]:
    result = []
    seen = set()
    for value in values:
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _int(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0
