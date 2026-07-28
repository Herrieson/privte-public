#!/usr/bin/env python3
"""Run non-LLM tabular baselines on PriVTE V3 structured evidence.

This script is deliberately lightweight and dependency-free. It treats the
privacy-filtered structured evidence fields as tabular inputs, never uses raw
media or text prompts, and uses target labels only for evaluation or for the
training folds of leave-one-out baselines.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from experiments.ordinal_metrics import (
        bootstrap_confidence_intervals,
        expected_ordinal_distance_to_votes,
        quadratic_weighted_kappa,
    )
except ModuleNotFoundError:  # Direct `python experiments/tabular/...py` execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ordinal_metrics import (  # type: ignore[no-redef]
        bootstrap_confidence_intervals,
        expected_ordinal_distance_to_votes,
        quadratic_weighted_kappa,
    )


RISK_LEVELS = [
    "no_observed_risk",
    "mild_risk",
    "moderate_risk",
    "high_risk",
]

ALL_OUTPUT_LEVELS = RISK_LEVELS + ["insufficient_evidence"]

ORDINAL_RISK_SCORES = {
    "no_observed_risk": 0,
    "mild_risk": 1,
    "moderate_risk": 2,
    "high_risk": 3,
}

ELEVATED_RISK_LEVELS = {"moderate_risk", "high_risk"}
NON_ELEVATED_RISK_LEVELS = {"no_observed_risk", "mild_risk"}

MISSING = "<missing>"

ORDINAL_MAPS = {
    "duration_bin": {
        "<5min": 0,
        "5-10min": 1,
        "10-20min": 2,
        "20-30min": 3,
        "30-45min": 4,
        ">=45min": 5,
    },
    "overall_posture_trend": {
        "mostly_visible_not_close": 0,
        "occasional_close_to_screen": 1,
        "frequent_close_to_screen": 2,
    },
    "interaction_intensity": {
        "No clear": 0,
        "none": 0,
        "Low": 1,
        "low": 1,
        "Elevated": 2,
        "medium": 2,
        "High": 3,
        "high": 3,
    },
    "repetitive_operation_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
    },
    "screen_gaze_ratio_bin": {
        "none": 0,
        "not_reliably_estimable": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "stable_screen_context_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "face_observability": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "hand_observability": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "device_observability": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "quality_motion_confounding_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "elevated": 3,
        "high": 4,
        "very_high": 5,
    },
    "motion_confounding_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "elevated": 3,
        "high": 4,
        "very_high": 5,
    },
    "category_diversity_level": {
        "none": 0,
        "single": 1,
        "low": 2,
        "medium": 3,
        "high": 4,
    },
    "category_switching_level": {
        "none": 0,
        "single": 1,
        "low": 2,
        "medium": 3,
        "high": 4,
    },
    "longest_single_category_duration_bin": {
        "none": 0,
        "very_short": 1,
        "short": 2,
        "medium": 3,
        "long": 4,
        "very_long": 5,
    },
    "usage_coverage_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "session_level": {
        "low": 0,
        "typical": 1,
        "elevated": 2,
        "high": 3,
    },
    "within_session_variability": {
        "low": 0,
        "medium": 1,
        "high": 2,
    },
    "within_session_trend": {
        "decreasing": 0,
        "stable": 1,
        "increasing": 2,
        "not_reliably_estimable": 1,
    },
    "elevated_or_high_observation_share": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "high_observation_share": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "coverage_level": {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "very_high": 4,
    },
    "self_reported_use_frequency_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "night_use_frequency_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "night_use_duration_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "game_related_use_duration_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "video_related_use_duration_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "fiction_related_use_duration_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "digital_content_spending_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "self_reported_problematic_use_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "academic_functioning_risk_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "sleep_risk_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "low_physical_activity_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
    "overall_questionnaire_risk_signal": {
        "low": 0,
        "medium": 1,
        "elevated": 2,
        "high": 3,
    },
}

NUMERIC_FEATURES = [
    "total_valid_duration_minutes",
    "analyzed_window_count",
    "event_window_count",
    "behavior_event_count",
    "auxiliary_observation_count",
    "quality_only_observation_count",
    "weak_proxy_observation_count",
    "episode_detector_count",
    "confirmed_interaction_window_count",
    "possible_interaction_window_count",
    "device_region_motion_window_count",
    "strong_repetitive_proxy_window_count",
    "passive_screen_window_count",
    "stable_screen_context_window_count",
    "longest_passive_screen_streak",
    "longest_confirmed_interaction_streak",
    "unique_window_state_count",
    "behavior_episode_count",
    "longest_repeated_state_streak",
    "positive_evidence_fact_count",
    "weak_proxy_evidence_fact_count",
    "counter_evidence_fact_count",
    "quality_limitation_fact_count",
    "scene_usable_window_count",
    "scene_gated_window_count",
]

CATEGORICAL_FEATURES = [
    "duration_bin",
    "overall_posture_trend",
    "interaction_intensity",
    "repetitive_operation_level",
    "motion_confounding_level",
    "screen_gaze_ratio_bin",
    "stable_screen_context_level",
    "blink_rate_trend",
    "eye_closure_proxy_level",
    "face_observability",
    "hand_observability",
    "device_observability",
    "gaze_estimation_quality",
    "quality_motion_confounding_level",
    "negative_evidence_summary",
    "evidence_balance",
    "dominant_session_state",
    "engagement_trajectory",
    "temporal_interaction_pattern",
    "trigger_counts",
    "event_confidence_counts",
    "evidence_role_counts",
    "suppressed_event_triggers",
    "episode_detector_counts",
    "dominant_window_state_counts",
    "session_scene_status",
    "scene_usable_observation_level",
    "scene_status_counts",
]

DEFAULT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

AUXILIARY_FEATURES = [
    "dominant_app_category",
    "category_duration_bins",
    "category_diversity_level",
    "category_switching_level",
    "longest_single_category_duration_bin",
    "late_session_app_use_continued",
    "usage_coverage_level",
    "session_level",
    "within_session_variability",
    "within_session_trend",
    "elevated_or_high_observation_share",
    "high_observation_share",
    "coverage_level",
    "self_reported_use_frequency_signal",
    "night_use_frequency_signal",
    "night_use_duration_signal",
    "game_related_use_duration_signal",
    "video_related_use_duration_signal",
    "fiction_related_use_duration_signal",
    "digital_content_spending_signal",
    "self_reported_problematic_use_signal",
    "academic_functioning_risk_signal",
    "sleep_risk_signal",
    "low_physical_activity_signal",
    "overall_questionnaire_risk_signal",
]


@dataclass
class Sample:
    sample_id: str
    label: str
    features: dict[str, Any]
    risk_label_counts: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run privacy-safe non-LLM tabular baselines on V3 evidence."
    )
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for metrics, predictions, and feature tables.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/tabular_baselines"),
        help="Root used when --output-dir is omitted.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Run tag used in --output-root/<run-tag>/ when --output-dir is omitted.",
    )
    parser.add_argument(
        "--features",
        choices=["core", "extended", "auxiliary"],
        default="extended",
        help=(
            "core uses compact V3 video fields; extended adds more V3 "
            "structured fields; auxiliary uses only non-video privacy-filtered "
            "app, heart-rate, and questionnaire summary fields."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path: Path, item: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(item, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            json.dump(row, file, ensure_ascii=False, sort_keys=True)
            file.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def ordinal_distance_report(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    distances = []
    signed_distances = []
    excluded = 0
    for gold, pred in pairs:
        if gold not in ORDINAL_RISK_SCORES or pred not in ORDINAL_RISK_SCORES:
            excluded += 1
            continue
        signed = ORDINAL_RISK_SCORES[pred] - ORDINAL_RISK_SCORES[gold]
        signed_distances.append(signed)
        distances.append(abs(signed))

    total = len(distances)
    squared = [distance * distance for distance in distances]
    return {
        "evaluated_records": total,
        "excluded_records": excluded,
        "mae": round(sum(distances) / total, 4) if total else 0.0,
        "rmse": round((sum(squared) / total) ** 0.5, 4) if total else 0.0,
        "exact_match_rate": round(
            safe_div(sum(1 for distance in distances if distance == 0), total), 4
        ),
        "within_one_level_rate": round(
            safe_div(sum(1 for distance in distances if distance <= 1), total), 4
        ),
        "severe_error_rate_distance_ge_2": round(
            safe_div(sum(1 for distance in distances if distance >= 2), total), 4
        ),
        "mean_signed_error": round(sum(signed_distances) / total, 4) if total else 0.0,
        "overestimation_rate": round(
            safe_div(sum(1 for signed in signed_distances if signed > 0), total), 4
        ),
        "underestimation_rate": round(
            safe_div(sum(1 for signed in signed_distances if signed < 0), total), 4
        ),
    }


def elevated_risk_binary_report(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    tp = fp = tn = fn = excluded = 0
    for gold, pred in pairs:
        if gold not in ELEVATED_RISK_LEVELS | NON_ELEVATED_RISK_LEVELS:
            excluded += 1
            continue
        if pred not in ELEVATED_RISK_LEVELS | NON_ELEVATED_RISK_LEVELS:
            excluded += 1
            continue
        gold_positive = gold in ELEVATED_RISK_LEVELS
        pred_positive = pred in ELEVATED_RISK_LEVELS
        if gold_positive and pred_positive:
            tp += 1
        elif not gold_positive and pred_positive:
            fp += 1
        elif not gold_positive and not pred_positive:
            tn += 1
        else:
            fn += 1

    total = tp + fp + tn + fn
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "positive_definition": "moderate_risk_or_high_risk",
        "evaluated_records": total,
        "excluded_records": excluded,
        "accuracy": round(safe_div(tp + tn, total), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def target_label(record: dict[str, Any]) -> str | None:
    label = record.get("target_label", {})
    if not isinstance(label, dict) or not label.get("available"):
        return None
    risk_level = label.get("risk_level")
    return risk_level if risk_level in RISK_LEVELS else None


def preprocessor_evidence(record: dict[str, Any]) -> dict[str, Any]:
    evidence = record.get("evidence", {})
    feature_blocks = evidence.get("feature_blocks", {})
    preprocessor = feature_blocks.get("preprocessor_evidence", {})
    return preprocessor if isinstance(preprocessor, dict) else {}


def compact_counter(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return ";".join(f"{key}={value}" for key, value in sorted(counter.items()))


def event_counter(events: list[dict[str, Any]], key: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for event in events:
        if isinstance(event, dict) and event.get(key) is not None:
            counts[str(event[key])] += 1
    return counts


def event_quality_counter(events: list[dict[str, Any]], key: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for event in events:
        if not isinstance(event, dict):
            continue
        value = event.get("quality_metrics", {}).get(key)
        if value is not None:
            counts[str(value)] += 1
    return counts


def detector_policy_summary(global_features: dict[str, Any]) -> dict[str, Any]:
    summary = global_features.get("detector_policy_summary", {})
    if isinstance(summary, dict):
        return summary
    stateful = global_features.get("stateful_behavior_summary", {})
    if isinstance(stateful, dict):
        nested = stateful.get("detector_policy_summary", {})
        if isinstance(nested, dict):
            return nested
    return {}


def dominant_window_state_counter(stateful: dict[str, Any]) -> Counter[str]:
    state_space = stateful.get("state_space_summary", {})
    counts = state_space.get("dominant_window_state_counts", {})
    if not isinstance(counts, dict):
        return Counter()
    return Counter({str(key): int(value) for key, value in counts.items()})


def episode_detector_counter(stateful: dict[str, Any]) -> Counter[str]:
    detectors = stateful.get("episode_detectors", [])
    counts: Counter[str] = Counter()
    if not isinstance(detectors, list):
        return counts
    for detector in detectors:
        if isinstance(detector, dict) and detector.get("detector_name"):
            counts[str(detector["detector_name"])] += 1
    return counts


def extract_features(record: dict[str, Any]) -> dict[str, Any]:
    preprocessor = preprocessor_evidence(record)
    session = preprocessor.get("session_metadata", {})
    global_features = preprocessor.get("global_features", {})
    quality = preprocessor.get("quality_summary", {})
    events = preprocessor.get("event_windows", [])
    if not isinstance(session, dict):
        session = {}
    if not isinstance(global_features, dict):
        global_features = {}
    if not isinstance(quality, dict):
        quality = {}
    if not isinstance(events, list):
        events = []

    stateful = global_features.get("stateful_behavior_summary", {})
    if not isinstance(stateful, dict):
        stateful = {}
    state_space = stateful.get("state_space_summary", {})
    if not isinstance(state_space, dict):
        state_space = {}
    temporal = stateful.get("temporal_behavior_summary", {})
    if not isinstance(temporal, dict):
        temporal = {}
    policy = detector_policy_summary(global_features)

    role_counts = Counter(
        {
            str(key): int(value)
            for key, value in policy.get("evidence_role_counts", {}).items()
        }
    )
    suppressed_trigger_counts = Counter(
        {
            str(key): int(value)
            for key, value in policy.get("suppressed_event_triggers", {}).items()
        }
    )

    features = {
        "duration_bin": session.get("duration_bin", ""),
        "total_valid_duration_minutes": session.get("total_valid_duration_minutes", 0),
        "analyzed_window_count": session.get("analyzed_window_count", 0),
        "event_window_count": session.get("event_window_count", len(events)),
        "trigger_counts": compact_counter(event_counter(events, "trigger_type")),
        "event_confidence_counts": compact_counter(
            event_quality_counter(events, "event_confidence")
        ),
        "behavior_event_count": policy.get("behavior_event_count", 0),
        "auxiliary_observation_count": policy.get("auxiliary_observation_count", 0),
        "quality_only_observation_count": policy.get(
            "quality_only_observation_count", 0
        ),
        "weak_proxy_observation_count": policy.get("weak_proxy_observation_count", 0),
        "episode_detector_count": policy.get("episode_detector_count", 0),
        "evidence_role_counts": compact_counter(role_counts),
        "suppressed_event_triggers": compact_counter(suppressed_trigger_counts),
        "episode_detector_counts": compact_counter(episode_detector_counter(stateful)),
        "overall_posture_trend": global_features.get("overall_posture_trend", ""),
        "interaction_intensity": global_features.get("interaction_intensity", ""),
        "repetitive_operation_level": global_features.get(
            "repetitive_operation_level", ""
        ),
        "motion_confounding_level": global_features.get("motion_confounding_level", ""),
        "screen_gaze_ratio_bin": global_features.get("screen_gaze_ratio_bin", ""),
        "stable_screen_context_level": global_features.get(
            "stable_screen_context_level", ""
        ),
        "blink_rate_trend": global_features.get("blink_rate_trend", ""),
        "eye_closure_proxy_level": global_features.get("eye_closure_proxy_level", ""),
        "face_observability": quality.get("face_observability", ""),
        "hand_observability": quality.get("hand_observability", ""),
        "device_observability": quality.get("device_observability", ""),
        "gaze_estimation_quality": quality.get("gaze_estimation_quality", ""),
        "quality_motion_confounding_level": quality.get("motion_confounding_level", ""),
        "session_scene_status": quality.get("session_scene_status", ""),
        "scene_usable_window_count": quality.get("scene_usable_window_count", 0),
        "scene_gated_window_count": quality.get("scene_gated_window_count", 0),
        "scene_usable_observation_level": quality.get(
            "scene_usable_observation_level", ""
        ),
        "scene_status_counts": compact_mapping(
            quality.get("scene_status_counts", {})
        ),
        "negative_evidence_summary": compact_counter(
            Counter(global_features.get("negative_evidence_summary", []))
        ),
        "evidence_balance": global_features.get("evidence_balance", ""),
        "confirmed_interaction_window_count": global_features.get(
            "confirmed_interaction_window_count", 0
        ),
        "possible_interaction_window_count": global_features.get(
            "possible_interaction_window_count", 0
        ),
        "device_region_motion_window_count": global_features.get(
            "device_region_motion_window_count", 0
        ),
        "strong_repetitive_proxy_window_count": global_features.get(
            "strong_repetitive_proxy_window_count", 0
        ),
        "dominant_session_state": temporal.get("dominant_session_state", ""),
        "engagement_trajectory": temporal.get("engagement_trajectory", ""),
        "temporal_interaction_pattern": temporal.get(
            "temporal_interaction_pattern", ""
        ),
        "passive_screen_window_count": temporal.get("passive_screen_window_count", 0),
        "stable_screen_context_window_count": temporal.get(
            "stable_screen_context_window_count", 0
        ),
        "longest_passive_screen_streak": temporal.get(
            "longest_passive_screen_streak", 0
        ),
        "longest_confirmed_interaction_streak": temporal.get(
            "longest_confirmed_interaction_streak", 0
        ),
        "unique_window_state_count": state_space.get("unique_window_state_count", 0),
        "behavior_episode_count": state_space.get("behavior_episode_count", 0),
        "longest_repeated_state_streak": state_space.get(
            "longest_repeated_state_streak", 0
        ),
        "positive_evidence_fact_count": state_space.get(
            "positive_evidence_fact_count", 0
        ),
        "weak_proxy_evidence_fact_count": state_space.get(
            "weak_proxy_evidence_fact_count", 0
        ),
        "counter_evidence_fact_count": state_space.get("counter_evidence_fact_count", 0),
        "quality_limitation_fact_count": state_space.get(
            "quality_limitation_fact_count", 0
        ),
        "dominant_window_state_counts": compact_counter(
            dominant_window_state_counter(stateful)
        ),
    }
    return features


def auxiliary_package(record: dict[str, Any]) -> dict[str, Any]:
    package = record.get("auxiliary_text_evidence_package", {})
    return package if isinstance(package, dict) else {}


def compact_mapping(mapping: dict[str, Any]) -> str:
    if not isinstance(mapping, dict):
        return ""
    return ";".join(
        f"{key}={value}"
        for key, value in sorted(mapping.items())
        if value not in (None, "")
    )


def extract_auxiliary_features(record: dict[str, Any]) -> dict[str, Any]:
    auxiliary = auxiliary_package(record)
    app = auxiliary.get("coarse_app_use_summary", {})
    heart = auxiliary.get("heart_rate_summary", {})
    questionnaire = auxiliary.get("questionnaire_risk_signal_summary", {})
    if not isinstance(app, dict):
        app = {}
    if not isinstance(heart, dict):
        heart = {}
    if not isinstance(questionnaire, dict):
        questionnaire = {}

    return {
        "dominant_app_category": app.get("dominant_app_category", ""),
        "category_duration_bins": compact_mapping(app.get("category_duration_bins", {})),
        "category_diversity_level": app.get("category_diversity_level", ""),
        "category_switching_level": app.get("category_switching_level", ""),
        "longest_single_category_duration_bin": app.get(
            "longest_single_category_duration_bin", ""
        ),
        "late_session_app_use_continued": app.get("late_session_app_use_continued", ""),
        "usage_coverage_level": app.get("usage_coverage_level", ""),
        "session_level": heart.get("session_level", ""),
        "within_session_variability": heart.get("within_session_variability", ""),
        "within_session_trend": heart.get("within_session_trend", ""),
        "elevated_or_high_observation_share": heart.get(
            "elevated_or_high_observation_share", ""
        ),
        "high_observation_share": heart.get("high_observation_share", ""),
        "coverage_level": heart.get("coverage_level", ""),
        "self_reported_use_frequency_signal": questionnaire.get(
            "self_reported_use_frequency_signal", ""
        ),
        "night_use_frequency_signal": questionnaire.get(
            "night_use_frequency_signal", ""
        ),
        "night_use_duration_signal": questionnaire.get(
            "night_use_duration_signal", ""
        ),
        "game_related_use_duration_signal": questionnaire.get(
            "game_related_use_duration_signal", ""
        ),
        "video_related_use_duration_signal": questionnaire.get(
            "video_related_use_duration_signal", ""
        ),
        "fiction_related_use_duration_signal": questionnaire.get(
            "fiction_related_use_duration_signal", ""
        ),
        "digital_content_spending_signal": questionnaire.get(
            "digital_content_spending_signal", ""
        ),
        "self_reported_problematic_use_signal": questionnaire.get(
            "self_reported_problematic_use_signal", ""
        ),
        "academic_functioning_risk_signal": questionnaire.get(
            "academic_functioning_risk_signal", ""
        ),
        "sleep_risk_signal": questionnaire.get("sleep_risk_signal", ""),
        "low_physical_activity_signal": questionnaire.get(
            "low_physical_activity_signal", ""
        ),
        "overall_questionnaire_risk_signal": questionnaire.get(
            "overall_questionnaire_risk_signal", ""
        ),
    }


def feature_names(mode: str) -> list[str]:
    if mode == "auxiliary":
        return AUXILIARY_FEATURES
    if mode == "quality_only":
        return [
            "duration_bin",
            "total_valid_duration_minutes",
            "analyzed_window_count",
            "face_observability",
            "hand_observability",
            "device_observability",
            "quality_motion_confounding_level",
            "session_scene_status",
            "scene_usable_window_count",
            "scene_gated_window_count",
            "scene_usable_observation_level",
            "scene_status_counts",
        ]
    if mode == "core":
        return [
            "duration_bin",
            "total_valid_duration_minutes",
            "analyzed_window_count",
            "event_window_count",
            "confirmed_interaction_window_count",
            "possible_interaction_window_count",
            "passive_screen_window_count",
            "stable_screen_context_window_count",
            "interaction_intensity",
            "repetitive_operation_level",
            "screen_gaze_ratio_bin",
            "quality_motion_confounding_level",
            "session_scene_status",
            "scene_usable_window_count",
            "scene_gated_window_count",
            "scene_usable_observation_level",
        ]
    return DEFAULT_FEATURES


def load_samples(
    path: Path,
    selected_features: list[str],
    *,
    feature_mode: str,
) -> list[Sample]:
    records = read_jsonl(path)
    samples = []
    for record in records:
        label = target_label(record)
        if not label:
            continue
        all_features = (
            extract_auxiliary_features(record)
            if feature_mode == "auxiliary"
            else extract_features(record)
        )
        features = {name: all_features.get(name, "") for name in selected_features}
        samples.append(
            Sample(
                sample_id=str(record.get("sample_id", "")),
                label=label,
                features=features,
                risk_label_counts=(
                    record.get("target_label", {}).get("risk_label_counts", {})
                    if isinstance(record.get("target_label"), dict)
                    else {}
                ),
            )
        )
    return samples


def as_number(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def ordinal_value(name: str, value: Any) -> float | None:
    mapping = ORDINAL_MAPS.get(name)
    if not mapping:
        return None
    return float(mapping.get(str(value), 0))


def is_numeric_feature(name: str) -> bool:
    return name in NUMERIC_FEATURES


def feature_distance(
    left: dict[str, Any],
    right: dict[str, Any],
    selected_features: list[str],
    ranges: dict[str, float],
) -> float:
    total = 0.0
    used = 0
    for name in selected_features:
        left_ordinal = ordinal_value(name, left.get(name))
        right_ordinal = ordinal_value(name, right.get(name))
        if left_ordinal is not None and right_ordinal is not None:
            scale = ranges.get(name, 1.0) or 1.0
            total += abs(left_ordinal - right_ordinal) / scale
        elif is_numeric_feature(name):
            scale = ranges.get(name, 1.0) or 1.0
            total += abs(as_number(left.get(name)) - as_number(right.get(name))) / scale
        else:
            total += 0.0 if str(left.get(name, MISSING)) == str(right.get(name, MISSING)) else 1.0
        used += 1
    return total / used if used else 0.0


def numeric_ranges(samples: list[Sample], selected_features: list[str]) -> dict[str, float]:
    ranges = {}
    for name in selected_features:
        values = []
        for sample in samples:
            ordinal = ordinal_value(name, sample.features.get(name))
            values.append(ordinal if ordinal is not None else as_number(sample.features.get(name)))
        if values:
            ranges[name] = max(values) - min(values) or 1.0
    return ranges


def majority_label(training: list[Sample]) -> str:
    counts = Counter(sample.label for sample in training)
    if not counts:
        return "insufficient_evidence"
    return counts.most_common(1)[0][0]


def predict_rule(features: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    duration = as_number(features.get("total_valid_duration_minutes"))
    analyzed_windows = as_number(features.get("analyzed_window_count"))
    scene_usable = as_number(features.get("scene_usable_window_count"))
    scene_gate_available = "scene_usable_window_count" in features
    if duration < 5 or analyzed_windows < 2 or (
        scene_gate_available and scene_usable <= 0
    ):
        return (
            "insufficient_evidence",
            {
                "reason": "very_limited_observation",
                "duration": duration,
                "analyzed_windows": analyzed_windows,
                "scene_usable_windows": scene_usable,
            },
        )

    event_windows = as_number(features.get("event_window_count"))
    confirmed = as_number(features.get("confirmed_interaction_window_count"))
    possible = as_number(features.get("possible_interaction_window_count"))
    passive = as_number(features.get("passive_screen_window_count"))
    stable = as_number(features.get("stable_screen_context_window_count"))
    repetitive = ordinal_value(
        "repetitive_operation_level",
        features.get("repetitive_operation_level"),
    ) or 0.0
    interaction = ordinal_value(
        "interaction_intensity",
        features.get("interaction_intensity"),
    ) or 0.0
    gaze = ordinal_value("screen_gaze_ratio_bin", features.get("screen_gaze_ratio_bin")) or 0.0
    confounding = ordinal_value(
        "quality_motion_confounding_level",
        features.get("quality_motion_confounding_level"),
    ) or 0.0

    score = 0.0
    score += min(event_windows, 6) * 0.35
    score += confirmed * 1.25
    score += possible * 0.55
    score += passive * 0.28
    score += stable * 0.22
    score += repetitive * 1.1
    score += interaction * 0.9
    score += gaze * 0.45
    score -= max(confounding - 2, 0) * 0.35

    if score >= 6.0 and (confirmed >= 2 or repetitive >= 2 or event_windows >= 6):
        label = "moderate_risk"
    elif score >= 1.8:
        label = "mild_risk"
    else:
        label = "no_observed_risk"

    return (
        label,
        {
            "score": round(score, 4),
            "event_windows": event_windows,
            "confirmed": confirmed,
            "possible": possible,
            "passive": passive,
            "stable": stable,
            "repetitive": repetitive,
            "interaction": interaction,
            "gaze": gaze,
            "confounding": confounding,
        },
    )


def predict_auxiliary_rule(features: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    coverage = ordinal_value("usage_coverage_level", features.get("usage_coverage_level")) or 0
    heart_coverage = ordinal_value("coverage_level", features.get("coverage_level")) or 0
    if coverage <= 0 and heart_coverage <= 0 and not features.get(
        "overall_questionnaire_risk_signal"
    ):
        return "insufficient_evidence", {"reason": "no_auxiliary_summary_available"}

    score = 0.0
    dominant_app = str(features.get("dominant_app_category", ""))
    if dominant_app == "game":
        score += 1.1
    elif dominant_app == "short_video_or_entertainment":
        score += 0.8
    elif dominant_app in {"social_communication", "music_audio", "reading_or_novel"}:
        score += 0.3

    duration = ordinal_value(
        "longest_single_category_duration_bin",
        features.get("longest_single_category_duration_bin"),
    ) or 0.0
    score += duration * 0.25
    if features.get("late_session_app_use_continued") is True:
        score += 0.4

    score += (
        ordinal_value(
            "elevated_or_high_observation_share",
            features.get("elevated_or_high_observation_share"),
        )
        or 0.0
    ) * 0.25
    score += (
        ordinal_value("high_observation_share", features.get("high_observation_share"))
        or 0.0
    ) * 0.35

    questionnaire_fields = [
        "night_use_frequency_signal",
        "night_use_duration_signal",
        "game_related_use_duration_signal",
        "video_related_use_duration_signal",
        "fiction_related_use_duration_signal",
        "digital_content_spending_signal",
        "self_reported_problematic_use_signal",
        "academic_functioning_risk_signal",
        "sleep_risk_signal",
        "low_physical_activity_signal",
    ]
    questionnaire_score = sum(
        ordinal_value(name, features.get(name)) or 0.0 for name in questionnaire_fields
    )
    score += questionnaire_score * 0.22

    overall = ordinal_value(
        "overall_questionnaire_risk_signal",
        features.get("overall_questionnaire_risk_signal"),
    ) or 0.0
    score += overall * 0.35

    if score >= 5.8:
        label = "moderate_risk"
    elif score >= 2.0:
        label = "mild_risk"
    else:
        label = "no_observed_risk"

    return (
        label,
        {
            "score": round(score, 4),
            "dominant_app_category": dominant_app,
            "longest_single_category_duration_ordinal": duration,
            "questionnaire_score": questionnaire_score,
            "overall_questionnaire_ordinal": overall,
        },
    )


def predict_knn(
    sample: Sample,
    training: list[Sample],
    selected_features: list[str],
    ranges: dict[str, float],
    k: int,
) -> tuple[str, dict[str, Any]]:
    if not training:
        return "insufficient_evidence", {"neighbors": []}
    distances = [
        (
            feature_distance(sample.features, other.features, selected_features, ranges),
            other,
        )
        for other in training
    ]
    distances.sort(key=lambda item: (item[0], item[1].sample_id))
    neighbors = distances[: min(k, len(distances))]
    weights: Counter[str] = Counter()
    for distance, neighbor in neighbors:
        weights[neighbor.label] += 1.0 / (distance + 1e-6)
    if not weights:
        label = majority_label(training)
    else:
        label = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return (
        label,
        {
            "neighbors": [
                {
                    "sample_id": neighbor.sample_id,
                    "label": neighbor.label,
                    "distance": round(distance, 4),
                }
                for distance, neighbor in neighbors
            ],
            "weighted_votes": {key: round(value, 4) for key, value in weights.items()},
        },
    )


def discretize_feature(name: str, value: Any) -> str:
    ordinal = ordinal_value(name, value)
    if ordinal is not None:
        return str(int(ordinal))
    if is_numeric_feature(name):
        number = as_number(value)
        if number <= 0:
            return "0"
        if number == 1:
            return "1"
        if number <= 3:
            return "2-3"
        if number <= 6:
            return "4-6"
        return "7+"
    value_text = str(value) if value not in (None, "") else MISSING
    return value_text


def predict_naive_bayes(
    sample: Sample,
    training: list[Sample],
    selected_features: list[str],
) -> tuple[str, dict[str, Any]]:
    if not training:
        return "insufficient_evidence", {"class_log_scores": {}}
    class_counts = Counter(item.label for item in training)
    feature_values: dict[str, set[str]] = {name: set() for name in selected_features}
    per_class_feature_counts: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for item in training:
        for name in selected_features:
            value = discretize_feature(name, item.features.get(name))
            feature_values[name].add(value)
            per_class_feature_counts[item.label][name][value] += 1
    class_log_scores = {}
    total = len(training)
    classes = sorted(class_counts)
    for label in classes:
        score = math.log((class_counts[label] + 1) / (total + len(classes)))
        for name in selected_features:
            value = discretize_feature(name, sample.features.get(name))
            vocab_size = max(len(feature_values[name]), 1)
            count = per_class_feature_counts[label][name][value]
            score += math.log((count + 1) / (class_counts[label] + vocab_size))
        class_log_scores[label] = score
    label = sorted(class_log_scores.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return (
        label,
        {
            "class_log_scores": {
                key: round(value, 4) for key, value in sorted(class_log_scores.items())
            }
        },
    )


def evidence_sufficiency(
    features: dict[str, Any],
    *,
    feature_mode: str,
) -> tuple[bool, dict[str, Any]]:
    """Gate ordinal prediction on model-facing evidence availability."""

    if feature_mode == "auxiliary":
        app_coverage = ordinal_value(
            "usage_coverage_level", features.get("usage_coverage_level")
        ) or 0.0
        heart_coverage = ordinal_value(
            "coverage_level", features.get("coverage_level")
        ) or 0.0
        questionnaire = bool(features.get("overall_questionnaire_risk_signal"))
        sufficient = app_coverage > 0 or heart_coverage > 0 or questionnaire
        return sufficient, {
            "app_coverage": app_coverage,
            "heart_coverage": heart_coverage,
            "questionnaire_summary_available": questionnaire,
        }

    duration = as_number(features.get("total_valid_duration_minutes"))
    windows = as_number(features.get("analyzed_window_count"))
    device = ordinal_value(
        "device_observability", features.get("device_observability")
    ) or 0.0
    motion = ordinal_value(
        "quality_motion_confounding_level",
        features.get("quality_motion_confounding_level"),
    ) or 0.0
    observable_behavior_windows = sum(
        as_number(features.get(name))
        for name in (
            "event_window_count",
            "confirmed_interaction_window_count",
            "possible_interaction_window_count",
            "passive_screen_window_count",
            "stable_screen_context_window_count",
        )
    )
    explicit_device_quality_available = bool(features.get("device_observability"))
    device_gate = device >= 1 if explicit_device_quality_available else observable_behavior_windows > 0
    sufficient = duration >= 5 and windows >= 2 and device_gate and motion < 5
    return sufficient, {
        "duration_minutes": duration,
        "analyzed_windows": windows,
        "device_observability_ordinal": device,
        "explicit_device_quality_available": explicit_device_quality_available,
        "observable_behavior_window_sum": observable_behavior_windows,
        "motion_confounding_ordinal": motion,
    }


def predict_ordinal_centroid(
    sample: Sample,
    training: list[Sample],
    selected_features: list[str],
    ranges: dict[str, float],
) -> tuple[str, dict[str, Any]]:
    """Predict an ordered score from inverse distances to label prototypes."""

    by_label: dict[str, list[Sample]] = defaultdict(list)
    for item in training:
        by_label[item.label].append(item)
    label_distances = {}
    for label, members in by_label.items():
        distances = [
            feature_distance(sample.features, member.features, selected_features, ranges)
            for member in members
        ]
        label_distances[label] = sum(distances) / len(distances)
    weighted_scores = []
    for label, distance in label_distances.items():
        if label not in ORDINAL_RISK_SCORES:
            continue
        weight = 1.0 / (distance + 1e-6)
        weighted_scores.append((ORDINAL_RISK_SCORES[label], weight))
    if not weighted_scores:
        return "insufficient_evidence", {"reason": "no_ordinal_training_labels"}
    score = sum(value * weight for value, weight in weighted_scores) / sum(
        weight for _, weight in weighted_scores
    )
    rounded = min(max(round(score), 0), 3)
    label = RISK_LEVELS[rounded]
    return label, {
        "continuous_ordinal_score": round(score, 4),
        "label_mean_distances": {
            key: round(value, 4) for key, value in sorted(label_distances.items())
        },
    }


def _binary_nb_probability(
    sample: Sample,
    training: list[Sample],
    selected_features: list[str],
    *,
    threshold: int,
) -> float:
    classes = [False, True]
    class_counts = Counter(
        ORDINAL_RISK_SCORES.get(item.label, -1) >= threshold for item in training
    )
    values: dict[str, set[str]] = {name: set() for name in selected_features}
    counts: dict[bool, dict[str, Counter[str]]] = {
        False: defaultdict(Counter),
        True: defaultdict(Counter),
    }
    for item in training:
        target = ORDINAL_RISK_SCORES.get(item.label, -1) >= threshold
        for name in selected_features:
            value = discretize_feature(name, item.features.get(name))
            values[name].add(value)
            counts[target][name][value] += 1
    log_scores = {}
    total = len(training)
    for target in classes:
        score = math.log((class_counts[target] + 1) / (total + 2))
        for name in selected_features:
            value = discretize_feature(name, sample.features.get(name))
            vocab = max(len(values[name]), 1)
            score += math.log(
                (counts[target][name][value] + 1) / (class_counts[target] + vocab)
            )
        log_scores[target] = score
    maximum = max(log_scores.values())
    positive = math.exp(log_scores[True] - maximum)
    negative = math.exp(log_scores[False] - maximum)
    return positive / (positive + negative)


def predict_cumulative_ordinal(
    sample: Sample,
    training: list[Sample],
    selected_features: list[str],
) -> tuple[str, dict[str, Any]]:
    """Fit three cumulative binary boundaries and enforce ordinal monotonicity."""

    probabilities = [
        _binary_nb_probability(
            sample,
            training,
            selected_features,
            threshold=threshold,
        )
        for threshold in (1, 2, 3)
    ]
    monotonic = []
    ceiling = 1.0
    for probability in probabilities:
        ceiling = min(ceiling, probability)
        monotonic.append(ceiling)
    score = sum(probability >= 0.5 for probability in monotonic)
    return RISK_LEVELS[score], {
        "cumulative_probabilities_raw": [round(value, 4) for value in probabilities],
        "cumulative_probabilities_monotonic": [
            round(value, 4) for value in monotonic
        ],
        "ordinal_score": score,
    }


def evaluate_predictions(
    samples: list[Sample],
    predictions: dict[str, str],
) -> dict[str, Any]:
    confusion = {
        gold: {pred: 0 for pred in ALL_OUTPUT_LEVELS} for gold in RISK_LEVELS
    }
    for sample in samples:
        pred = predictions.get(sample.sample_id, "insufficient_evidence")
        if pred not in ALL_OUTPUT_LEVELS:
            pred = "insufficient_evidence"
        confusion[sample.label][pred] += 1

    correct = sum(confusion[label].get(label, 0) for label in RISK_LEVELS)
    total = len(samples)
    per_label = {}
    observed_f1 = []
    for label in RISK_LEVELS:
        tp = confusion[label].get(label, 0)
        fp = sum(
            confusion[gold].get(label, 0) for gold in RISK_LEVELS if gold != label
        )
        fn = sum(
            confusion[label].get(pred, 0)
            for pred in ALL_OUTPUT_LEVELS
            if pred != label
        )
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support:
            observed_f1.append(f1)
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    target_counts = Counter(sample.label for sample in samples)
    predicted_counts = Counter(predictions.get(sample.sample_id) for sample in samples)
    majority = target_counts.most_common(1)[0] if target_counts else (None, 0)
    majority_accuracy = majority[1] / total if total else 0.0
    accuracy = correct / total if total else 0.0
    ordinal_pairs = [
        (sample.label, predictions.get(sample.sample_id))
        for sample in samples
    ]
    non_abstained = [
        sample
        for sample in samples
        if predictions.get(sample.sample_id) in RISK_LEVELS
    ]
    selective_correct = sum(
        predictions.get(sample.sample_id) == sample.label for sample in non_abstained
    )
    selective_f1 = []
    for label in RISK_LEVELS:
        support = sum(sample.label == label for sample in non_abstained)
        if not support:
            continue
        tp = sum(
            sample.label == label and predictions.get(sample.sample_id) == label
            for sample in non_abstained
        )
        fp = sum(
            sample.label != label and predictions.get(sample.sample_id) == label
            for sample in non_abstained
        )
        fn = sum(
            sample.label == label and predictions.get(sample.sample_id) != label
            for sample in non_abstained
        )
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        selective_f1.append(safe_div(2 * precision * recall, precision + recall))
    base_report = {
        "records": total,
        "accuracy": round(accuracy, 4),
        "macro_f1_observed_labels": (
            round(sum(observed_f1) / len(observed_f1), 4) if observed_f1 else 0.0
        ),
        "majority_baseline": {
            "label": majority[0],
            "accuracy": round(majority_accuracy, 4),
        },
        "model_minus_majority_accuracy": round(accuracy - majority_accuracy, 4),
        "coverage_non_abstained": round(safe_div(len(non_abstained), total), 4),
        "abstention_rate": round(
            safe_div(total - len(non_abstained), total), 4
        ),
        "selective_accuracy_non_abstained": round(
            safe_div(selective_correct, len(non_abstained)), 4
        ),
        "selective_macro_f1_observed_labels": round(
            safe_div(sum(selective_f1), len(selective_f1)), 4
        ),
        "target_label_counts": dict(target_counts),
        "predicted_label_counts": dict(predicted_counts),
        "ordinal_distance": ordinal_distance_report(ordinal_pairs),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(ordinal_pairs),
        "human_vote_distribution_distance": expected_ordinal_distance_to_votes(
            [
                (predictions.get(sample.sample_id), sample.risk_label_counts)
                for sample in samples
            ]
        ),
        "elevated_risk_binary": elevated_risk_binary_report(ordinal_pairs),
        "screen_positive_rate": round(
            safe_div(
                sum(
                    1
                    for sample in samples
                    if predictions.get(sample.sample_id)
                    in ELEVATED_RISK_LEVELS | {"insufficient_evidence"}
                ),
                len(samples),
            ),
            4,
        ),
        "per_label": per_label,
        "confusion": confusion,
    }
    base_report["bootstrap_confidence_intervals"] = bootstrap_confidence_intervals(
        samples,
        lambda sampled: _bootstrap_tabular_metrics(sampled, predictions),
        metric_names=["accuracy", "macro_f1", "ordinal_mae", "within_one_level_rate"],
    )
    return base_report


def _bootstrap_tabular_metrics(
    samples: list[Sample], predictions: dict[str, str]
) -> dict[str, float]:
    total = len(samples)
    correct = sum(predictions.get(sample.sample_id) == sample.label for sample in samples)
    f1_values = []
    for label in RISK_LEVELS:
        support = sum(sample.label == label for sample in samples)
        if not support:
            continue
        tp = sum(
            sample.label == label and predictions.get(sample.sample_id) == label
            for sample in samples
        )
        fp = sum(
            sample.label != label and predictions.get(sample.sample_id) == label
            for sample in samples
        )
        fn = sum(
            sample.label == label and predictions.get(sample.sample_id) != label
            for sample in samples
        )
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1_values.append(safe_div(2 * precision * recall, precision + recall))
    ordinal = ordinal_distance_report(
        [(sample.label, predictions.get(sample.sample_id)) for sample in samples]
    )
    return {
        "accuracy": safe_div(correct, total),
        "macro_f1": safe_div(sum(f1_values), len(f1_values)),
        "ordinal_mae": float(ordinal["mae"]),
        "within_one_level_rate": float(ordinal["within_one_level_rate"]),
    }


def leave_one_out(
    samples: list[Sample],
    selected_features: list[str],
    method: str,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    predictions = {}
    details = {}
    ranges = numeric_ranges(samples, selected_features)
    for index, sample in enumerate(samples):
        training = samples[:index] + samples[index + 1 :]
        if method == "majority":
            label = majority_label(training)
            detail = {"training_label_counts": dict(Counter(item.label for item in training))}
        elif method == "knn1":
            label, detail = predict_knn(sample, training, selected_features, ranges, k=1)
        elif method == "knn3":
            label, detail = predict_knn(sample, training, selected_features, ranges, k=3)
        elif method == "naive_bayes":
            label, detail = predict_naive_bayes(sample, training, selected_features)
        elif method == "ordinal_centroid":
            label, detail = predict_ordinal_centroid(
                sample, training, selected_features, ranges
            )
        elif method in {"cumulative_ordinal", "two_stage_ordinal"}:
            if method == "two_stage_ordinal":
                sufficient, gate = evidence_sufficiency(
                    sample.features,
                    feature_mode=(
                        "auxiliary"
                        if selected_features == AUXILIARY_FEATURES
                        else "video"
                    ),
                )
                if not sufficient:
                    label, detail = "insufficient_evidence", {
                        "stage": "evidence_sufficiency_gate",
                        "gate": gate,
                    }
                    predictions[sample.sample_id] = label
                    details[sample.sample_id] = detail
                    continue
            label, detail = predict_cumulative_ordinal(
                sample, training, selected_features
            )
            if method == "two_stage_ordinal":
                detail = {"stage": "ordinal_risk_prediction", "gate": gate, **detail}
        else:
            raise ValueError(f"Unknown method: {method}")
        predictions[sample.sample_id] = label
        details[sample.sample_id] = detail
    return predictions, details


def direct_rule(
    samples: list[Sample],
    *,
    feature_mode: str,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    predictions = {}
    details = {}
    for sample in samples:
        if feature_mode == "auxiliary":
            label, detail = predict_auxiliary_rule(sample.features)
        else:
            label, detail = predict_rule(sample.features)
        predictions[sample.sample_id] = label
        details[sample.sample_id] = detail
    return predictions, details


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    tag = args.run_tag or args.evidence_jsonl.stem.replace("evidence.", "")
    return args.output_root / tag


def prediction_rows(
    samples: list[Sample],
    selected_features: list[str],
    method_predictions: dict[str, dict[str, str]],
    method_details: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = []
    for sample in samples:
        base = {
            "sample_id": sample.sample_id,
            "target_label": sample.label,
            "target_risk_label_counts": json.dumps(
                sample.risk_label_counts, ensure_ascii=False, sort_keys=True
            ),
        }
        for method, predictions in method_predictions.items():
            pred = predictions.get(sample.sample_id, "")
            base[f"{method}_prediction"] = pred
            base[f"{method}_correct"] = pred == sample.label
            base[f"{method}_detail"] = json.dumps(
                method_details.get(method, {}).get(sample.sample_id, {}),
                ensure_ascii=False,
                sort_keys=True,
            )
        for name in selected_features:
            base[name] = sample.features.get(name, "")
        rows.append(base)
    return rows


def feature_table(samples: list[Sample], selected_features: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": sample.sample_id,
            "target_label": sample.label,
            "target_risk_label_counts": json.dumps(
                sample.risk_label_counts, ensure_ascii=False, sort_keys=True
            ),
            **{name: sample.features.get(name, "") for name in selected_features},
        }
        for sample in samples
    ]


def main() -> int:
    args = parse_args()
    selected_features = feature_names(args.features)
    samples = load_samples(
        args.evidence_jsonl,
        selected_features,
        feature_mode=args.features,
    )
    out_dir = output_dir(args)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory exists and is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    method_predictions = {}
    method_details = {}
    for method in (
        "majority",
        "rule",
        "naive_bayes",
        "knn1",
        "knn3",
        "ordinal_centroid",
        "cumulative_ordinal",
        "two_stage_ordinal",
    ):
        if method == "rule":
            predictions, details = direct_rule(samples, feature_mode=args.features)
        else:
            predictions, details = leave_one_out(samples, selected_features, method)
        method_predictions[method] = predictions
        method_details[method] = details

    metrics = {
        method: evaluate_predictions(samples, predictions)
        for method, predictions in method_predictions.items()
    }
    best_method = sorted(
        metrics,
        key=lambda method: (
            -metrics[method]["macro_f1_observed_labels"],
            -metrics[method]["accuracy"],
            method,
        ),
    )[0] if metrics else None

    report = {
        "schema_version": "privte_tabular_baseline.v0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_jsonl": str(args.evidence_jsonl),
        "records": len(samples),
        "feature_mode": args.features,
        "feature_names": selected_features,
        "method_note": (
            "majority, naive_bayes, knn, ordinal-centroid, cumulative-ordinal, "
            "and two-stage ordinal methods use leave-one-out evaluation; rule is "
            "a fixed transparent heuristic. The two-stage method gates evidence "
            "sufficiency before ordinal risk prediction."
        ),
        "privacy_note": (
            "The tabular baseline uses privacy-filtered structured evidence fields only. "
            "It does not read raw videos, frames, paths, text_evidence, app names, "
            "heart-rate values, questionnaire answers, or target labels as input features."
        ),
        "best_method_by_macro_f1": best_method,
        "metrics": metrics,
    }

    rows = prediction_rows(samples, selected_features, method_predictions, method_details)
    method_fields = []
    for method in method_predictions:
        method_fields.extend(
            [f"{method}_prediction", f"{method}_correct", f"{method}_detail"]
        )
    write_csv(
        out_dir / "predictions.csv",
        rows,
        ["sample_id", "target_label"] + method_fields + selected_features,
    )
    write_jsonl(out_dir / "predictions.jsonl", rows)
    write_csv(
        out_dir / "features.csv",
        feature_table(samples, selected_features),
        ["sample_id", "target_label"] + selected_features,
    )
    write_json(out_dir / "metrics.json", report)

    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"metrics={out_dir / 'metrics.json'}")
    print(f"predictions={out_dir / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
