#!/usr/bin/env python3
"""Audit PriVTE evidence JSONL for obvious public-input privacy leaks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


BLOCKED_TEXT_PATTERNS = {
    "raw_data_path": re.compile(r"data/[^\s\"']+|/home/|\\\\"),
    "video_directory_id": re.compile(r"\b\d{6}_VID_\d{4}_\d{2}_\d{2}_"),
    "raw_clip_filename": re.compile(r"\bclip_\d+\.mp4\b"),
    "image_filename": re.compile(r"\.(png|jpg|jpeg|bmp)\b", re.IGNORECASE),
    "exact_clock_time": re.compile(r"\b(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?\b"),
    "frame_reference": re.compile(r"\bframe[_\s-]?\d+\b", re.IGNORECASE),
}

BLOCKED_PUBLIC_FIELD_NAMES = {
    "internal_debug",
    "raw_path",
    "raw_paths",
    "video_path",
    "clip_path",
    "clip_filename",
    "frame_index",
    "frame_indices",
    "coordinates",
    "landmarks",
    "bounding_box",
    "bbox",
    "exact_timestamp",
    "exact_timestamps",
}

MUST_BE_FALSE_FLAGS = {
    "raw_video_included",
    "raw_images_included",
    "raw_audio_included",
    "ocr_text_included",
    "asr_text_included",
    "exact_timestamps_included",
    "high_frequency_coordinates_included",
    "face_embeddings_included",
    "screen_content_included",
    "questionnaire_answers_included",
    "exact_heart_rate_values_included",
    "app_names_included",
    "raw_paths_included",
}

STRICT_RELEASE_SCHEMAS = {
    "privte_llm_text_evidence.v8.canonical_ledger",
    "mdu_riskbench_non_video_text_evidence.v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit PriVTE public evidence fields for blocked privacy leaks."
    )
    parser.add_argument("evidence_jsonl", type=Path)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Maximum violation examples to print.",
    )
    parser.add_argument(
        "--strict-release",
        action="store_true",
        help=(
            "Require the current canonical-ledger public schema and reject "
            "legacy model-facing packages even when no blocked string is found."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional machine-readable aggregate audit report.",
    )
    return parser.parse_args()


def iter_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def public_payload(record: dict[str, Any]) -> dict[str, Any]:
    evidence = record.get("evidence", {})
    feature_blocks = evidence.get("feature_blocks", {})
    return {
        "sample_id": record.get("sample_id"),
        "llm_evidence_package": record.get("llm_evidence_package", {}),
        "auxiliary_text_evidence_package": record.get(
            "auxiliary_text_evidence_package", {}
        ),
        "text_evidence": record.get("text_evidence", ""),
        "privacy_processing_summary": feature_blocks.get(
            "preprocessor_evidence", {}
        ).get("privacy_processing_summary", {}),
    }


def iter_text_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        texts = []
        for item in value.values():
            texts.extend(iter_text_values(item))
        return texts
    if isinstance(value, list):
        texts = []
        for item in value:
            texts.extend(iter_text_values(item))
        return texts
    return []


def audit_text(sample_id: str, payload: dict[str, Any]) -> list[str]:
    decoded_text = "\n".join(iter_text_values(payload))
    violations = []
    for name, pattern in BLOCKED_TEXT_PATTERNS.items():
        match = pattern.search(decoded_text)
        if match:
            violations.append(
                f"{sample_id}: blocked text pattern {name}: {match.group(0)}"
            )
    return violations


def iter_field_names(value: Any) -> list[str]:
    if isinstance(value, dict):
        names = list(value)
        for item in value.values():
            names.extend(iter_field_names(item))
        return names
    if isinstance(value, list):
        names = []
        for item in value:
            names.extend(iter_field_names(item))
        return names
    return []


def audit_rendered_schema(
    sample_id: str,
    text_evidence: Any,
    *,
    strict_release: bool = False,
) -> list[str]:
    if not isinstance(text_evidence, str):
        return [f"{sample_id}: text_evidence is not a string"]
    try:
        package = json.loads(text_evidence)
    except json.JSONDecodeError as exc:
        return [f"{sample_id}: text_evidence is not valid JSON: {exc}"]
    blocked = sorted(set(iter_field_names(package)) & BLOCKED_PUBLIC_FIELD_NAMES)
    violations = [
        f"{sample_id}: blocked public field name: {field}" for field in blocked
    ]

    schema_version = package.get("schema_version") if isinstance(package, dict) else None
    if strict_release and schema_version not in STRICT_RELEASE_SCHEMAS:
        violations.append(
            f"{sample_id}: non-current release schema: {schema_version}"
        )

    is_compositional = isinstance(package, dict) and (
        package.get("schema_version")
        in {
            "privte_llm_text_evidence.v7.compositional_ledger",
            "privte_llm_text_evidence.v8.canonical_ledger",
        }
        or "ordered_evidence_ledger" in package
    )
    if not is_compositional:
        return violations

    evidence_ids: set[str] = set()
    for prefix, field in (
        ("W", "ordered_evidence_ledger"),
        ("T", "transition_candidates"),
        ("E", "episode_summary"),
        ("A", "auxiliary_evidence_ledger"),
    ):
        values = package.get(field, []) if isinstance(package, dict) else []
        if not isinstance(values, list):
            continue
        for item in values:
            if not isinstance(item, dict):
                continue
            evidence_id = item.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.startswith(prefix):
                violations.append(
                    f"{sample_id}: invalid {field} evidence ID: {evidence_id}"
                )
                continue
            evidence_ids.add(evidence_id)

    def referenced_ids(value: Any) -> list[str]:
        if isinstance(value, dict):
            ids = []
            for key, item in value.items():
                if key == "supporting_evidence_ids" and isinstance(item, list):
                    ids.extend(str(identifier) for identifier in item)
                else:
                    ids.extend(referenced_ids(item))
            return ids
        if isinstance(value, list):
            ids = []
            for item in value:
                ids.extend(referenced_ids(item))
            return ids
        return []

    unknown = sorted(set(referenced_ids(package)) - evidence_ids)
    if evidence_ids and unknown:
        violations.append(
            f"{sample_id}: public package references unknown evidence IDs: {unknown}"
        )
    return violations


def audit_privacy_flags(sample_id: str, payload: dict[str, Any]) -> list[str]:
    privacy = payload.get("privacy_processing_summary", {})
    violations = []
    for flag in MUST_BE_FALSE_FLAGS:
        if privacy.get(flag) is not False:
            violations.append(f"{sample_id}: privacy flag {flag} is not false")
    return violations


def main() -> int:
    args = parse_args()
    if not args.evidence_jsonl.exists():
        raise FileNotFoundError(args.evidence_jsonl)

    records = iter_records(args.evidence_jsonl)
    violations = []
    for record in records:
        sample_id = str(record.get("sample_id", "<missing_sample_id>"))
        payload = public_payload(record)
        violations.extend(audit_text(sample_id, payload))
        violations.extend(
            audit_rendered_schema(
                sample_id,
                record.get("text_evidence"),
                strict_release=args.strict_release,
            )
        )
        violations.extend(audit_privacy_flags(sample_id, payload))

    report = {
        "schema_version": "privte_privacy_evidence_audit.v1",
        "records": len(records),
        "strict_release": args.strict_release,
        "violation_count": len(violations),
        "examples": violations[: args.max_examples],
    }
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
