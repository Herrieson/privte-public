"""PriVTE preprocessor evidence schema v3.

V3 is a behavior-rich event timeline protocol. It keeps compact internal audit
details, but the LLM-facing renderer uses only privacy-filtered observation
scope, component summaries, behavior timeline, episode summaries, and
reliability notes.
"""

from __future__ import annotations

from typing import Any


PREPROCESSOR_V3_SCHEMA_VERSION = "privte_evidence_v3_compositional_ledger"

V3_TOP_LEVEL_FIELDS = {
    "schema_version",
    "sample_id",
    "observation_scope",
    "global_summary",
    "component_summary",
    "ordered_evidence_ledger",
    "transition_candidates",
    "behavior_timeline",
    "episode_summary",
    "evidence_balance",
    "reliability_note",
    "internal_debug",
    "requested_model_output",
}

V3_RISK_LEVELS = [
    "no_observed_risk",
    "mild_risk",
    "moderate_risk",
    "high_risk",
    "insufficient_evidence",
]

V3_REQUESTED_MODEL_OUTPUT = {
    "format": "json",
    "fields": {
        "evidence_sufficiency": {
            "status": ["sufficient", "usable_with_limitations", "insufficient"],
            "supporting_evidence_ids": "list[str]",
            "limitations": "list[str]",
        },
        "observed_patterns": "list[object]",
        "risk_level": V3_RISK_LEVELS,
        "confidence": ["low", "medium", "high"],
        "evidence_used": "list[evidence_id]",
        "counterevidence_used": "list[evidence_id]",
        "confidence_modifiers": "list[str]",
        "missing_information": "list[str]",
        "needs_human_review": "bool",
        "policy_check": {
            "diagnostic_claim_made": "bool",
            "unsupported_identity_emotion_or_speech_inference": "bool",
        },
    },
}


def build_v3_evidence(
    *,
    sample_id: str,
    observation_scope: dict[str, Any],
    global_summary: dict[str, Any],
    component_summary: dict[str, Any],
    ordered_evidence_ledger: list[dict[str, Any]],
    transition_candidates: list[dict[str, Any]],
    behavior_timeline: list[Any],
    episode_summary: list[Any],
    evidence_balance: dict[str, Any],
    reliability_note: list[str],
    internal_debug: dict[str, Any] | None = None,
    requested_model_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a privacy-filtered V3 behavior-timeline evidence object."""

    evidence = {
        "schema_version": PREPROCESSOR_V3_SCHEMA_VERSION,
        "sample_id": sample_id,
        "observation_scope": observation_scope,
        "global_summary": global_summary,
        "component_summary": component_summary,
        "ordered_evidence_ledger": ordered_evidence_ledger,
        "transition_candidates": transition_candidates,
        "behavior_timeline": behavior_timeline,
        "episode_summary": episode_summary,
        "evidence_balance": evidence_balance,
        "reliability_note": reliability_note,
        "internal_debug": internal_debug or {},
        "requested_model_output": requested_model_output or V3_REQUESTED_MODEL_OUTPUT,
    }
    errors = validate_v3_evidence(evidence)
    if errors:
        raise ValueError("; ".join(errors))
    return evidence


def validate_v3_evidence(evidence: dict[str, Any]) -> list[str]:
    """Return validation errors for a V3 evidence object."""

    errors: list[str] = []
    missing = V3_TOP_LEVEL_FIELDS - set(evidence)
    errors.extend(f"missing evidence.{field}" for field in sorted(missing))
    extra = set(evidence) - V3_TOP_LEVEL_FIELDS
    errors.extend(f"unexpected evidence.{field}" for field in sorted(extra))
    if evidence.get("schema_version") != PREPROCESSOR_V3_SCHEMA_VERSION:
        errors.append("invalid evidence.schema_version")

    object_fields = [
        "observation_scope",
        "global_summary",
        "component_summary",
        "evidence_balance",
        "internal_debug",
        "requested_model_output",
    ]
    for field in object_fields:
        if not isinstance(evidence.get(field), dict):
            errors.append(f"evidence.{field} must be an object")

    list_fields = [
        "ordered_evidence_ledger",
        "transition_candidates",
        "behavior_timeline",
        "episode_summary",
        "reliability_note",
    ]
    for field in list_fields:
        if not isinstance(evidence.get(field), list):
            errors.append(f"evidence.{field} must be a list")

    if not isinstance(evidence.get("sample_id"), str) or not evidence.get("sample_id"):
        errors.append("evidence.sample_id must be a non-empty string")

    if len(evidence.get("behavior_timeline", [])) > 12:
        errors.append("evidence.behavior_timeline must contain at most 12 items")
    if len(evidence.get("ordered_evidence_ledger", [])) > 12:
        errors.append("evidence.ordered_evidence_ledger must contain at most 12 items")
    if len(evidence.get("transition_candidates", [])) > 8:
        errors.append("evidence.transition_candidates must contain at most 8 items")
    if len(evidence.get("episode_summary", [])) > 5:
        errors.append("evidence.episode_summary must contain at most 5 items")
    if len(evidence.get("reliability_note", [])) > 5:
        errors.append("evidence.reliability_note must contain at most 5 items")

    evidence_ids: list[str] = []
    ids_by_field: dict[str, set[str]] = {}
    for prefix, field in (
        ("W", "ordered_evidence_ledger"),
        ("T", "transition_candidates"),
        ("E", "episode_summary"),
    ):
        for item in evidence.get(field, []):
            if not isinstance(item, dict):
                errors.append(f"evidence.{field} items must be objects")
                continue
            item_id = item.get("evidence_id")
            if not isinstance(item_id, str) or not item_id.startswith(prefix):
                errors.append(f"evidence.{field} item has invalid evidence_id")
                continue
            evidence_ids.append(item_id)
            ids_by_field.setdefault(field, set()).add(item_id)
    if len(evidence_ids) != len(set(evidence_ids)):
        errors.append("evidence IDs must be unique")

    window_ids = ids_by_field.get("ordered_evidence_ledger", set())
    for item in evidence.get("ordered_evidence_ledger", []):
        if not isinstance(item, dict):
            continue
        if item.get("claim_level") not in {None, "canonical_observation"}:
            errors.append("ledger item claim_level must be canonical_observation")
        if not isinstance(item.get("typed_claims"), list):
            errors.append("ledger item typed_claims must be a list")
        if not isinstance(item.get("quality_claims"), list):
            errors.append("ledger item quality_claims must be a list")
        claims = item.get("claims")
        if claims is not None:
            if not isinstance(claims, list):
                errors.append("ledger item claims must be a list")
            else:
                for claim in claims:
                    if not isinstance(claim, dict):
                        errors.append("ledger claims must be objects")
                        continue
                    if claim.get("claim_level") != "canonical_observation":
                        errors.append(
                            "ledger structured claim must be canonical_observation"
                        )
                    if not isinstance(claim.get("source_components"), list):
                        errors.append(
                            "ledger structured claim source_components must be a list"
                        )
    for field in ("transition_candidates", "episode_summary"):
        for item in evidence.get(field, []):
            if not isinstance(item, dict):
                continue
            expected_level = (
                "derived_transition"
                if field == "transition_candidates"
                else "derived_episode"
            )
            if item.get("claim_level") not in {None, expected_level}:
                errors.append(
                    f"evidence.{field} item claim_level must be {expected_level}"
                )
            support = item.get("supporting_evidence_ids", [])
            if not isinstance(support, list):
                errors.append(
                    f"evidence.{field} supporting_evidence_ids must be a list"
                )
                continue
            unknown = sorted(set(support) - window_ids)
            if unknown:
                errors.append(
                    f"evidence.{field} references unknown window IDs: {unknown}"
                )

    all_ids = set(evidence_ids)
    balance = evidence.get("evidence_balance", {})
    if isinstance(balance, dict):
        for field in ("positive_evidence", "counterevidence"):
            for item in balance.get(field, []):
                if not isinstance(item, dict):
                    errors.append(
                        f"evidence.evidence_balance.{field} items must be objects"
                    )
                    continue
                support = item.get("supporting_evidence_ids", [])
                if not isinstance(support, list):
                    errors.append(
                        f"evidence.evidence_balance.{field} supporting IDs must be a list"
                    )
                    continue
                unknown = sorted(set(support) - all_ids)
                if unknown:
                    errors.append(
                        f"evidence.evidence_balance.{field} references unknown IDs: {unknown}"
                    )
    return errors
