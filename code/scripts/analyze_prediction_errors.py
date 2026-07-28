#!/usr/bin/env python3
"""Build privacy-minimized test error analysis for local or LLM predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SCORES = {
    "no_observed_risk": 0,
    "mild_risk": 1,
    "moderate_risk": 2,
    "high_risk": 3,
}
ELEVATED = {"moderate_risk", "high_risk"}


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
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="test",
        help="Evidence split to analyze. Use 'all' for full-cohort zero-shot runs.",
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


def target_label(record: dict[str, Any]) -> str | None:
    value = record.get("target_label")
    if not isinstance(value, dict) or value.get("available") is False:
        return None
    label = value.get("risk_level")
    return str(label) if label in SCORES else None


def observation_scope(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("text_evidence")
    if isinstance(raw, str):
        try:
            package = json.loads(raw)
        except json.JSONDecodeError:
            package = None
        if isinstance(package, dict) and isinstance(
            package.get("observation_scope"), dict
        ):
            return package["observation_scope"]
    return {}


def sample_hash(sample_id: str) -> str:
    return hashlib.sha256(f"privte-error-analysis-v1:{sample_id}".encode()).hexdigest()[:16]


def main() -> int:
    args = parse_args()
    evidence = {
        str(row.get("sample_id") or ""): row
        for row in read_jsonl(args.evidence_jsonl)
        if row.get("sample_id")
        and (args.split == "all" or str(row.get("split")) == args.split)
    }
    predictions = {}
    for row in read_jsonl(args.predictions_jsonl):
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            predictions[sample_id] = row
    categories = Counter()
    errors_by_scene_status = Counter()
    errors_by_usable_windows = Counter()
    examples: list[dict[str, Any]] = []
    missing = []
    for sample_id, record in evidence.items():
        prediction_row = predictions.get(sample_id)
        if prediction_row is None:
            missing.append(sample_id)
            continue
        gold = target_label(record)
        prediction = (
            None
            if prediction_row.get("error")
            else prediction_label(prediction_row, args.prediction_field)
        )
        if gold is None:
            continue
        if prediction == "insufficient_evidence":
            category = "abstention"
            distance = None
        elif prediction not in SCORES:
            category = "invalid_prediction"
            distance = None
        else:
            signed = SCORES[prediction] - SCORES[gold]
            distance = abs(signed)
            if signed == 0:
                category = "correct"
            elif distance >= 2:
                category = "severe_overestimate" if signed > 0 else "severe_underestimate"
            elif signed > 0:
                category = "adjacent_overestimate"
            else:
                category = "adjacent_underestimate"
        categories[category] += 1
        if gold in ELEVATED and prediction not in ELEVATED:
            categories["elevated_risk_false_negative"] += 1
        if gold not in ELEVATED and prediction in ELEVATED:
            categories["elevated_risk_false_positive"] += 1
        if category == "correct":
            continue
        scope = observation_scope(record)
        scene_status = str(scope.get("session_scene_status") or "unknown")
        usable = str(scope.get("scene_usable_window_count") or "unknown")
        errors_by_scene_status[scene_status] += 1
        errors_by_usable_windows[usable] += 1
        if len(examples) < args.max_examples:
            examples.append(
                {
                    "sample_hash": sample_hash(sample_id),
                    "gold": gold,
                    "prediction": prediction or "<invalid>",
                    "error_category": category,
                    "ordinal_distance": distance,
                    "session_scene_status": scene_status,
                    "scene_usable_window_count": usable,
                }
            )
    if missing:
        raise SystemExit(f"Missing predictions for {len(missing)} test records")
    total = sum(
        count
        for key, count in categories.items()
        if key
        not in {"elevated_risk_false_negative", "elevated_risk_false_positive"}
    )
    report = {
        "schema_version": "privte_prediction_error_analysis.v1",
        "requested_split": args.split,
        "evaluated_records": total,
        # Retained for backward compatibility with existing paper scripts.
        "test_records": total if args.split == "test" else None,
        "error_category_counts": dict(categories),
        "error_rate": round(1 - categories.get("correct", 0) / total, 4)
        if total
        else 0.0,
        "errors_by_session_scene_status": dict(errors_by_scene_status),
        "errors_by_scene_usable_window_count": dict(errors_by_usable_windows),
        "anonymous_examples": examples,
        "interpretation": (
            "Examples are deterministic hashes for internal reconciliation. Error "
            "patterns remain candidate findings until cohort and label approval."
        ),
        "privacy_note": "No raw paths, media, auxiliary raw values, or participant IDs are emitted.",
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
                "evaluated_records": total,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
