#!/usr/bin/env python3
"""Evaluate frozen test predictions across predefined PriVTE quality strata."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tabular.run_tabular_baseline import (  # noqa: E402
    Sample,
    evaluate_predictions,
    target_label,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument(
        "--prediction-field",
        default="prediction",
        help=(
            "Prediction column to read from each JSONL row. Defaults to "
            "'prediction', including the standard LLM prediction object."
        ),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="test",
        help="Evidence split to evaluate. Use 'all' for full-cohort zero-shot runs.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def prediction_label(
    row: dict[str, Any], prediction_field: str = "prediction"
) -> str | None:
    prediction = row.get(prediction_field)
    if isinstance(prediction, str):
        return prediction
    if isinstance(prediction, dict):
        value = prediction.get("risk_level")
        return str(value) if value is not None else None
    return None


def v3_scope(record: dict[str, Any]) -> dict[str, Any]:
    text = record.get("text_evidence")
    if isinstance(text, str):
        try:
            rendered = json.loads(text)
        except json.JSONDecodeError:
            rendered = None
        if isinstance(rendered, dict) and isinstance(
            rendered.get("observation_scope"), dict
        ):
            return rendered["observation_scope"]
    package = record.get("llm_evidence_package")
    if isinstance(package, dict) and isinstance(package.get("observation_scope"), dict):
        return package["observation_scope"]
    evidence = record.get("evidence", {})
    feature_blocks = evidence.get("feature_blocks", {}) if isinstance(evidence, dict) else {}
    v3 = feature_blocks.get("v3_evidence", {}) if isinstance(feature_blocks, dict) else {}
    scope = v3.get("observation_scope", {}) if isinstance(v3, dict) else {}
    return scope if isinstance(scope, dict) else {}


def usable_window_bin(value: Any) -> str:
    try:
        count = max(int(value), 0)
    except (TypeError, ValueError):
        return "unknown"
    if count == 0:
        return "none_0"
    if count <= 5:
        return "limited_1_to_5"
    if count <= 11:
        return "broad_6_to_11"
    return "all_12_or_more"


def stratum_values(record: dict[str, Any]) -> dict[str, str]:
    scope = v3_scope(record)
    return {
        "scene_usable_window_bin": usable_window_bin(
            scope.get("scene_usable_window_count")
        ),
        "session_scene_status": str(scope.get("session_scene_status") or "unknown"),
        "quality_overall": str(scope.get("quality_overall") or "unknown"),
    }


def headline(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "records": metrics.get("records"),
        "accuracy": metrics.get("accuracy"),
        "macro_f1_observed_labels": metrics.get("macro_f1_observed_labels"),
        "ordinal_distance": metrics.get("ordinal_distance"),
        "quadratic_weighted_kappa": metrics.get("quadratic_weighted_kappa"),
        "elevated_risk_binary": metrics.get("elevated_risk_binary"),
        "per_label": metrics.get("per_label"),
    }


def main() -> int:
    args = parse_args()
    evidence = {
        str(row.get("sample_id") or ""): row
        for row in read_jsonl(args.evidence_jsonl)
        if row.get("sample_id")
    }
    predictions: dict[str, str] = {}
    duplicate_predictions = 0
    for row in read_jsonl(args.predictions_jsonl):
        sample_id = str(row.get("sample_id") or "")
        if row.get("error"):
            continue
        label = prediction_label(row, args.prediction_field)
        if not sample_id or not label:
            continue
        duplicate_predictions += int(sample_id in predictions)
        predictions[sample_id] = label

    grouped: dict[str, dict[str, list[Sample]]] = {
        dimension: defaultdict(list)
        for dimension in (
            "scene_usable_window_bin",
            "session_scene_status",
            "quality_overall",
        )
    }
    selected_samples: list[Sample] = []
    missing_predictions = []
    unknown_predictions = []
    for sample_id, record in evidence.items():
        if args.split != "all" and str(record.get("split") or "") != args.split:
            continue
        label = target_label(record)
        if not label:
            continue
        prediction = predictions.get(sample_id)
        if prediction is None:
            missing_predictions.append(sample_id)
            continue
        if prediction not in {
            "no_observed_risk",
            "mild_risk",
            "moderate_risk",
            "high_risk",
            "insufficient_evidence",
        }:
            unknown_predictions.append(sample_id)
            continue
        sample = Sample(
            sample_id=sample_id,
            label=label,
            features={},
            risk_label_counts=(record.get("target_label") or {}).get(
                "risk_label_counts", {}
            ),
        )
        selected_samples.append(sample)
        for dimension, value in stratum_values(record).items():
            grouped[dimension][value].append(sample)

    if missing_predictions or unknown_predictions:
        raise SystemExit(
            "Prediction coverage validation failed: "
            f"missing={len(missing_predictions)}, unknown={len(unknown_predictions)}"
        )
    strata = {}
    for dimension, groups in grouped.items():
        strata[dimension] = {
            value: headline(evaluate_predictions(samples, predictions))
            for value, samples in sorted(groups.items())
        }
    report = {
        "schema_version": "privte_prediction_quality_stratification.v1",
        "requested_split": args.split,
        "evaluated_records": len(selected_samples),
        # Retained for backward compatibility with existing paper scripts.
        "test_records": len(selected_samples) if args.split == "test" else None,
        "prediction_records_loaded": len(predictions),
        "duplicate_prediction_rows_overwritten": duplicate_predictions,
        "target_label_counts": dict(
            Counter(sample.label for sample in selected_samples)
        ),
        "strata": strata,
        "predefined_bins": {
            "scene_usable_window_bin": {
                "none_0": "0 usable windows",
                "limited_1_to_5": "1-5 usable windows",
                "broad_6_to_11": "6-11 usable windows",
                "all_12_or_more": "12 or more usable windows",
            }
        },
        "interpretation": (
            "Quality strata are descriptive sensitivity analyses. Small strata must "
            "not be used for stable subgroup claims or post-hoc model selection."
        ),
        "privacy_note": "Aggregate metrics only; no participant identifiers are emitted.",
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_json": str(args.output_json),
                "requested_split": args.split,
                "evaluated_records": len(selected_samples),
                "dimensions": list(strata),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
