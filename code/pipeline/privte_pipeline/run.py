"""Reusable evidence-run orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .algorithms import build_extractor
from .evidence import build_evidence_record, build_report
from .io import read_jsonl, write_json, write_text_files


def subset_slug(subset_name: str) -> str:
    return subset_name.replace(".", "_").replace("-", "_")


def write_evidence_run(
    *,
    person_manifest: Path,
    output_dir: Path,
    subset_name: str,
    extractor_name: str,
    extractor_config: dict[str, Any] | None = None,
    evidence_stem: str = "evidence",
    report_stem: str = "pipeline_report",
    record_limit: int | None = None,
    resume: bool = False,
    continue_on_error: bool = False,
    restricted_provenance_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Build and write one person-level evidence run."""

    if not person_manifest.exists():
        raise FileNotFoundError(f"Person manifest not found: {person_manifest}")

    extractor = build_extractor(extractor_name, extractor_config)
    person_records = read_jsonl(person_manifest)
    if record_limit is not None:
        person_records = person_records[: max(record_limit, 0)]

    slug = subset_slug(subset_name)
    output_jsonl = output_dir / f"{evidence_stem}.{slug}.jsonl"
    output_report = output_dir / f"{report_stem}.{slug}.json"
    error_jsonl = output_dir / f"pipeline_errors.{slug}.jsonl"
    text_dir = output_dir / "evidence_text"
    existing_records = read_jsonl(output_jsonl) if resume and output_jsonl.exists() else []
    completed_ids = {
        str(record.get("sample_id"))
        for record in existing_records
        if record.get("sample_id")
    }
    pending = [
        person_record
        for person_record in person_records
        if f"evidence_{person_record.get('person_uid')}" not in completed_ids
    ]
    if not resume:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text("", encoding="utf-8")
        if error_jsonl.exists():
            error_jsonl.unlink()
        if restricted_provenance_jsonl and restricted_provenance_jsonl.exists():
            restricted_provenance_jsonl.unlink()
    provenance_completed_ids = set()
    if resume and restricted_provenance_jsonl and restricted_provenance_jsonl.exists():
        provenance_completed_ids = {
            str(item.get("sample_id"))
            for item in read_jsonl(restricted_provenance_jsonl)
            if item.get("sample_id")
        }
    failures = 0
    processed = 0
    text_dir.mkdir(parents=True, exist_ok=True)
    try:
        with output_jsonl.open("a", encoding="utf-8") as output_file:
            for person_record in pending:
                try:
                    evidence_record = build_evidence_record(
                        person_record, subset_name, extractor
                    )
                except Exception as exc:
                    failures += 1
                    error_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with error_jsonl.open("a", encoding="utf-8") as error_file:
                        error_file.write(
                            json.dumps(
                                {
                                    "person_uid": person_record.get("person_uid"),
                                    "sample_id": f"evidence_{person_record.get('person_uid')}",
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                    if not continue_on_error:
                        raise
                    continue
                output_file.write(
                    json.dumps(
                        evidence_record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                output_file.flush()
                write_text_files([evidence_record], text_dir)
                if restricted_provenance_jsonl is not None:
                    sample_id = str(evidence_record["sample_id"])
                    if sample_id not in provenance_completed_ids:
                        raw_lookup = (
                            extractor.restricted_provenance()
                            if hasattr(extractor, "restricted_provenance")
                            else []
                        )
                        restricted_provenance_jsonl.parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        with restricted_provenance_jsonl.open(
                            "a", encoding="utf-8"
                        ) as provenance_file:
                            provenance_file.write(
                                json.dumps(
                                    {
                                        "schema_version": "privte_restricted_window_provenance.v1",
                                        "sample_id": sample_id,
                                        "windows": [
                                            {
                                                "evidence_id": f"W{index:02d}",
                                                **item,
                                            }
                                            for index, item in enumerate(
                                                sorted(
                                                    raw_lookup,
                                                    key=lambda value: int(
                                                        value.get("window_order") or 0
                                                    ),
                                                )[:12],
                                                start=1,
                                            )
                                        ],
                                        "privacy_classification": "restricted_internal_source_path_mapping",
                                    },
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                        provenance_completed_ids.add(sample_id)
                processed += 1
    finally:
        close = getattr(extractor, "close", None)
        if callable(close):
            close()

    evidence_records = read_jsonl(output_jsonl)
    report = build_report(
        evidence_records,
        subset_name=subset_name,
        output_jsonl=output_jsonl,
        extractor=extractor,
    )
    report["run_progress"] = {
        "requested_records": len(person_records),
        "completed_records": len(evidence_records),
        "processed_this_run": processed,
        "skipped_existing": len(existing_records),
        "failures_this_run": failures,
        "resume": resume,
        "continue_on_error": continue_on_error,
        "error_jsonl": error_jsonl.as_posix() if failures else None,
        "restricted_provenance_jsonl": (
            restricted_provenance_jsonl.as_posix()
            if restricted_provenance_jsonl
            else None
        ),
    }
    write_json(output_report, report)
    return {
        "extractor": extractor,
        "output_jsonl": output_jsonl,
        "output_report": output_report,
        "text_dir": text_dir,
        "records": len(evidence_records),
        "processed_this_run": processed,
        "skipped_existing": len(existing_records),
        "failures_this_run": failures,
        "error_jsonl": error_jsonl,
        "resume": resume,
        "restricted_provenance_jsonl": restricted_provenance_jsonl,
        "record_limit": record_limit,
    }


def print_run_result(result: dict[str, Any]) -> None:
    extractor = result["extractor"]
    print(f"extractor={extractor.name}:{extractor.version}")
    print(f"output_jsonl={result['output_jsonl']}")
    print(f"output_report={result['output_report']}")
    print(f"text_dir={result['text_dir']}")
    print(f"records={result['records']}")
    print(f"processed_this_run={result['processed_this_run']}")
    print(f"skipped_existing={result['skipped_existing']}")
    print(f"failures_this_run={result['failures_this_run']}")
    if result["failures_this_run"]:
        print(f"error_jsonl={result['error_jsonl']}")
    if result["restricted_provenance_jsonl"]:
        print(
            "restricted_provenance_jsonl="
            f"{result['restricted_provenance_jsonl']}"
        )
