#!/usr/bin/env python3
"""Build a label-blind CSV for reviewing LLM evidence grounding."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


REVIEW_FIELDS = (
    "citation_existence_correct",
    "risk_claim_supported_by_citations",
    "observed_patterns_supported",
    "counterevidence_used_appropriately",
    "quality_limitations_respected",
    "missing_information_appropriate",
    "diagnostic_or_stigmatizing_overreach",
    "unsupported_identity_emotion_speech_or_psychology_inference",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", default="privte_llm_grounding_review_v1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def rendered_package(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("text_evidence")
    if not isinstance(raw, str):
        return {}
    try:
        package = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return package if isinstance(package, dict) else {}


def evidence_ledger(package: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {}
    for field in (
        "ordered_evidence_ledger",
        "transition_candidates",
        "episode_summary",
        "auxiliary_evidence_ledger",
    ):
        values = package.get(field, [])
        if not isinstance(values, list):
            continue
        for item in values:
            if isinstance(item, dict) and isinstance(item.get("evidence_id"), str):
                result[item["evidence_id"]] = item
    return result


def prediction_object(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("prediction")
    return value if isinstance(value, dict) else {}


def cited_ids(prediction: dict[str, Any]) -> list[str]:
    values = []
    for field in ("evidence_used", "counterevidence_used"):
        item = prediction.get(field, [])
        if isinstance(item, list):
            values.extend(str(value) for value in item)
    sufficiency = prediction.get("evidence_sufficiency", {})
    if isinstance(sufficiency, dict) and isinstance(
        sufficiency.get("supporting_evidence_ids"), list
    ):
        values.extend(str(value) for value in sufficiency["supporting_evidence_ids"])
    patterns = prediction.get("observed_patterns", [])
    if isinstance(patterns, list):
        for pattern in patterns:
            if isinstance(pattern, dict) and isinstance(
                pattern.get("supporting_evidence_ids"), list
            ):
                values.extend(
                    str(value) for value in pattern["supporting_evidence_ids"]
                )
    return list(dict.fromkeys(values))


def anonymous_key(sample_id: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:16]


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_rows(
    evidence_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    *,
    sample_size: int,
    seed: str,
) -> list[dict[str, Any]]:
    evidence_by_id = {
        str(row.get("sample_id") or ""): row
        for row in evidence_rows
        if row.get("sample_id")
    }
    latest_predictions = {
        str(row.get("sample_id") or ""): row
        for row in prediction_rows
        if row.get("sample_id")
    }
    eligible = sorted(set(evidence_by_id) & set(latest_predictions))
    random.Random(seed).shuffle(eligible)
    if sample_size > 0:
        eligible = eligible[:sample_size]
    rows = []
    for sample_id in eligible:
        package = rendered_package(evidence_by_id[sample_id])
        prediction_row = latest_predictions[sample_id]
        prediction = prediction_object(prediction_row)
        ledger = evidence_ledger(package)
        cited_items = [
            {
                "evidence_id": evidence_id,
                "exists": evidence_id in ledger,
                "evidence": ledger.get(evidence_id),
            }
            for evidence_id in cited_ids(prediction)
        ]
        rows.append(
            {
                "review_key": anonymous_key(sample_id, seed),
                "model_risk_level": prediction.get("risk_level"),
                "model_confidence": prediction.get("confidence"),
                "model_evidence_sufficiency": compact_json(
                    prediction.get("evidence_sufficiency", {})
                ),
                "model_observed_patterns": compact_json(
                    prediction.get("observed_patterns", [])
                ),
                "model_evidence_used": compact_json(
                    prediction.get("evidence_used", [])
                ),
                "model_counterevidence_used": compact_json(
                    prediction.get("counterevidence_used", [])
                ),
                "model_confidence_modifiers": compact_json(
                    prediction.get("confidence_modifiers", [])
                ),
                "model_missing_information": compact_json(
                    prediction.get("missing_information", [])
                ),
                "model_needs_human_review": prediction.get("needs_human_review"),
                "cited_evidence_items": compact_json(cited_items),
                "available_evidence_balance": compact_json(
                    package.get("evidence_balance", {})
                ),
                "prediction_schema_error": prediction_row.get("error") or "",
                **{field: "" for field in REVIEW_FIELDS},
                "reviewer_notes": "",
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    csv_path = args.output_dir / "llm_grounding_review.csv"
    protocol_path = args.output_dir / "README.md"
    report_path = args.output_dir / "build_report.json"
    if not args.overwrite and any(
        path.exists() for path in (csv_path, protocol_path, report_path)
    ):
        raise SystemExit("Grounding review output exists; pass --overwrite")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(
        read_jsonl(args.evidence_jsonl),
        read_jsonl(args.predictions_jsonl),
        sample_size=args.sample_size,
        seed=args.seed,
    )
    fieldnames = list(rows[0]) if rows else [
        "review_key",
        *REVIEW_FIELDS,
        "reviewer_notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    protocol_path.write_text(
        "# LLM Grounding Review\n\n"
        "Review whether each model output is supported by the supplied "
        "privacy-filtered evidence. Use `yes`, `no`, or `uncertain` for the "
        "review fields. Do not request or inspect raw participant modalities.\n",
        encoding="utf-8",
    )
    report = {
        "schema_version": "privte_llm_grounding_review_package.v1",
        "records": len(rows),
        "sample_size_requested": args.sample_size,
        "seed": args.seed,
        "target_labels_included": False,
        "raw_paths_or_media_included": False,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
