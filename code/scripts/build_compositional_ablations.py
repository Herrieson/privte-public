#!/usr/bin/env python3
"""Build deterministic, privacy-preserving PriVTE representation ablations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


SETTINGS = (
    "global_summary_only",
    "bag_of_components",
    "ordered_W_only",
    "timeline_only",
    "full_package",
    "shuffled_W",
    "remove_T",
    "remove_E",
    "remove_T_and_E",
    "mask_counterevidence",
    "mask_quality_limitations",
    "mask_observability_and_confidence",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=SETTINGS,
        default=list(SETTINGS),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def scaffold(package: dict[str, Any]) -> dict[str, Any]:
    """Retain task and scope fields shared by every controlled condition."""

    return {
        "schema_version": "privte_llm_text_evidence.v8.canonical_ledger",
        "sample_id": package.get("sample_id"),
        "task": copy.deepcopy(package.get("task", {})),
        "observation_scope": copy.deepcopy(package.get("observation_scope", {})),
        "evidence_contract": copy.deepcopy(package.get("evidence_contract", {})),
        "requested_model_output": copy.deepcopy(
            package.get("requested_model_output", {})
        ),
    }


def source_v3(record: dict[str, Any]) -> dict[str, Any]:
    evidence = record.get("evidence", {})
    if not isinstance(evidence, dict):
        return {}
    feature_blocks = evidence.get("feature_blocks", {})
    if not isinstance(feature_blocks, dict):
        return {}
    value = feature_blocks.get("v3_evidence", {})
    return value if isinstance(value, dict) else {}


def rendered_package(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("text_evidence")
    if not isinstance(raw, str):
        raise ValueError(f"{record.get('sample_id')}: text_evidence is not a string")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{record.get('sample_id')}: text_evidence is not an object")
    if value.get("schema_version") != "privte_llm_text_evidence.v8.canonical_ledger":
        raise ValueError(
            f"{record.get('sample_id')}: expected canonical V8 text evidence"
        )
    return value


def deterministic_shuffle(values: list[Any], sample_id: str) -> list[Any]:
    result = copy.deepcopy(values)
    seed = int.from_bytes(
        hashlib.sha256(f"privte-shuffled-W-v1:{sample_id}".encode()).digest()[:8],
        byteorder="big",
    )
    random.Random(seed).shuffle(result)
    if len(result) > 1 and result == values:
        result = result[1:] + result[:1]
    return result


def remove_keys_recursive(value: Any, blocked_substrings: tuple[str, ...]) -> Any:
    if isinstance(value, dict):
        return {
            key: remove_keys_recursive(item, blocked_substrings)
            for key, item in value.items()
            if not any(part in key.lower() for part in blocked_substrings)
        }
    if isinstance(value, list):
        return [remove_keys_recursive(item, blocked_substrings) for item in value]
    return copy.deepcopy(value)


def remove_evidence_references(value: Any, blocked_prefixes: tuple[str, ...]) -> Any:
    """Remove references to an ablated derived layer from nested structures."""

    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "supporting_evidence_ids" and isinstance(item, list):
                result[key] = [
                    identifier
                    for identifier in item
                    if not str(identifier).startswith(blocked_prefixes)
                ]
            else:
                result[key] = remove_evidence_references(item, blocked_prefixes)
        return result
    if isinstance(value, list):
        return [remove_evidence_references(item, blocked_prefixes) for item in value]
    return copy.deepcopy(value)


def mask_counterevidence(package: dict[str, Any]) -> None:
    balance = package.get("evidence_balance")
    if isinstance(balance, dict):
        balance.pop("counterevidence", None)
        policy = balance.get("interpretation_policy")
        if isinstance(policy, list):
            balance["interpretation_policy"] = [
                item
                for item in policy
                if "counterevidence" not in str(item).lower()
                and "absence" not in str(item).lower()
            ]
    contract = package.get("evidence_contract")
    if isinstance(contract, dict):
        contract.pop("absence_is_counterevidence_only_when_observable", None)
    for window in package.get("ordered_evidence_ledger", []):
        if (
            isinstance(window, dict)
            and window.get("evidence_role") == "counterevidence_when_observable"
        ):
            window["evidence_role"] = "neutral_observation"


def mask_quality_limitations(package: dict[str, Any]) -> dict[str, Any]:
    requested_output = copy.deepcopy(package.get("requested_model_output", {}))
    masked = remove_keys_recursive(package, ("limitations", "reliability_note"))
    masked["requested_model_output"] = requested_output
    balance = masked.get("evidence_balance")
    if isinstance(balance, dict):
        policy = balance.get("interpretation_policy")
        if isinstance(policy, list):
            balance["interpretation_policy"] = [
                item for item in policy if "quality" not in str(item).lower()
            ]
    for window in masked.get("ordered_evidence_ledger", []):
        if isinstance(window, dict) and window.get("evidence_role") == "quality_limitation":
            window["evidence_role"] = "neutral_observation"
    return masked


def package_for_setting(
    record: dict[str, Any], setting: str
) -> dict[str, Any]:
    original = rendered_package(record)
    v3 = source_v3(record)
    sample_id = str(record.get("sample_id") or "")
    if not sample_id:
        raise ValueError("record is missing sample_id")
    base = scaffold(original)

    if setting == "global_summary_only":
        base["global_summary"] = copy.deepcopy(v3.get("global_summary", {}))
        return base
    if setting == "bag_of_components":
        base["component_summary"] = copy.deepcopy(v3.get("component_summary", {}))
        return base
    if setting == "ordered_W_only":
        base["ordered_evidence_ledger"] = copy.deepcopy(
            original.get("ordered_evidence_ledger", [])
        )
        return base
    if setting == "timeline_only":
        base["behavior_timeline"] = copy.deepcopy(v3.get("behavior_timeline", []))
        return base
    if setting == "shuffled_W":
        base["ordered_evidence_ledger"] = deterministic_shuffle(
            original.get("ordered_evidence_ledger", []), sample_id
        )
        return base

    package = copy.deepcopy(original)
    if setting == "full_package":
        package["global_summary"] = copy.deepcopy(v3.get("global_summary", {}))
        package["component_summary"] = copy.deepcopy(v3.get("component_summary", {}))
        package["behavior_timeline"] = copy.deepcopy(
            v3.get("behavior_timeline", [])
        )
        return package
    if setting == "remove_T":
        package["transition_candidates"] = []
        return remove_evidence_references(package, ("T",))
    if setting == "remove_E":
        package["episode_summary"] = []
        return remove_evidence_references(package, ("E",))
    if setting == "remove_T_and_E":
        package["transition_candidates"] = []
        package["episode_summary"] = []
        return remove_evidence_references(package, ("T", "E"))
    if setting == "mask_counterevidence":
        mask_counterevidence(package)
        return package
    if setting == "mask_quality_limitations":
        return mask_quality_limitations(package)
    if setting == "mask_observability_and_confidence":
        requested_output = copy.deepcopy(package.get("requested_model_output", {}))
        package = remove_keys_recursive(package, ("observability", "confidence"))
        package["requested_model_output"] = requested_output
        return package
    raise ValueError(f"unknown setting: {setting}")


def canonical_llm_package(text_package: dict[str, Any]) -> dict[str, Any]:
    """Mirror the controlled text view without exposing text-only extra prose."""

    allowed = {
        "sample_id",
        "task",
        "observation_scope",
        "evidence_contract",
        "ordered_evidence_ledger",
        "transition_candidates",
        "episode_summary",
        "evidence_balance",
        "reliability_note",
        "requested_model_output",
        "global_summary",
        "component_summary",
        "behavior_timeline",
    }
    package = {
        key: copy.deepcopy(value)
        for key, value in text_package.items()
        if key in allowed
    }
    package["schema_version"] = "mdu_riskbench_llm_evidence.v3.canonical_ledger"
    return package


def transform_record(record: dict[str, Any], setting: str) -> dict[str, Any]:
    transformed = copy.deepcopy(record)
    package = package_for_setting(record, setting)
    transformed["llm_evidence_package"] = canonical_llm_package(package)
    transformed["text_evidence"] = json.dumps(
        package, ensure_ascii=False, separators=(",", ":")
    )
    return transformed


def write_setting(
    records: list[dict[str, Any]],
    setting: str,
    output_root: Path,
    *,
    overwrite: bool,
) -> None:
    output_dir = output_root / setting
    output_jsonl = output_dir / f"evidence.{setting}.jsonl"
    report_json = output_dir / "build_report.json"
    if not overwrite and (output_jsonl.exists() or report_json.exists()):
        raise FileExistsError(f"output exists for {setting}; pass --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    transformed = [transform_record(record, setting) for record in records]
    with output_jsonl.open("w", encoding="utf-8") as file:
        for record in transformed:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")
    text_lengths = [len(record["text_evidence"]) for record in transformed]
    report = {
        "schema_version": "privte_compositional_ablation_build.v1",
        "status": "candidate_unapproved",
        "setting": setting,
        "records": len(transformed),
        "split_counts": dict(Counter(str(row.get("split")) for row in transformed)),
        "text_character_count": {
            "minimum": min(text_lengths, default=0),
            "mean": sum(text_lengths) / len(text_lengths) if text_lengths else 0,
            "maximum": max(text_lengths, default=0),
        },
        "determinism": (
            "shuffled_W uses SHA-256(sample_id)-seeded fixed permutation"
            if setting == "shuffled_W"
            else "deterministic field transformation"
        ),
        "label_policy": "Target labels and splits are retained only for frozen evaluation and are not placed in text_evidence.",
    }
    report_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    records = read_jsonl(args.input_jsonl)
    if not records:
        raise SystemExit("input evidence JSONL is empty")
    for setting in args.settings:
        write_setting(records, setting, args.output_root, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "output_root": str(args.output_root),
                "records": len(records),
                "settings": args.settings,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
