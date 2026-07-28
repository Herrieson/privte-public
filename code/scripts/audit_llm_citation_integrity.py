#!/usr/bin/env python3
"""Audit whether saved LLM evidence citations exist in the supplied package."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_llm_grounding_review_package import (
    cited_ids,
    evidence_ledger,
    prediction_object,
    rendered_package,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def audit(
    evidence_rows: list[dict[str, Any]], prediction_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    evidence = {
        str(row.get("sample_id") or ""): row
        for row in evidence_rows
        if row.get("sample_id")
    }
    total_citations = 0
    valid_citations = 0
    records_with_citations = 0
    records_all_valid = 0
    records_without_citations = 0
    missing_evidence_records = 0
    invalid_ids = Counter()
    prefix_counts = Counter()
    for row in prediction_rows:
        sample_id = str(row.get("sample_id") or "")
        evidence_row = evidence.get(sample_id)
        if evidence_row is None:
            missing_evidence_records += 1
            continue
        ledger = evidence_ledger(rendered_package(evidence_row))
        citations = cited_ids(prediction_object(row))
        if not citations:
            records_without_citations += 1
            continue
        records_with_citations += 1
        all_valid = True
        for evidence_id in citations:
            total_citations += 1
            prefix_counts[evidence_id[:1] or "<empty>"] += 1
            if evidence_id in ledger:
                valid_citations += 1
            else:
                all_valid = False
                invalid_ids[evidence_id] += 1
        records_all_valid += int(all_valid)
    evaluated = len(prediction_rows) - missing_evidence_records
    return {
        "prediction_records": len(prediction_rows),
        "evaluated_records": evaluated,
        "missing_evidence_records": missing_evidence_records,
        "records_with_citations": records_with_citations,
        "records_without_citations": records_without_citations,
        "record_citation_coverage": round(records_with_citations / evaluated, 4)
        if evaluated
        else 0.0,
        "records_with_all_citations_valid": records_all_valid,
        "all_citations_valid_record_rate": round(
            records_all_valid / records_with_citations, 4
        )
        if records_with_citations
        else 0.0,
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "citation_id_validity_rate": round(valid_citations / total_citations, 4)
        if total_citations
        else 0.0,
        "citation_prefix_counts": dict(sorted(prefix_counts.items())),
        "invalid_citation_ids": dict(invalid_ids.most_common()),
        "interpretation": (
            "This audit checks identifier existence only. It does not determine "
            "whether a cited item semantically supports the model's claim."
        ),
    }


def main() -> int:
    args = parse_args()
    report = {
        "schema_version": "privte_llm_citation_integrity_audit.v1",
        **audit(read_jsonl(args.evidence_jsonl), read_jsonl(args.predictions_jsonl)),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["missing_evidence_records"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
