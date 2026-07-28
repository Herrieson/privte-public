#!/usr/bin/env python3
"""Run a text-only LLM baseline on PriVTE evidence JSONL.

This runner is intentionally provider-light. It calls any OpenAI-compatible
`/chat/completions` endpoint using only the Python standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

try:
    from experiments.ordinal_metrics import (
        bootstrap_confidence_intervals,
        expected_ordinal_distance_to_votes,
        quadratic_weighted_kappa,
    )
except ModuleNotFoundError:  # Direct `python experiments/llm/...py` execution.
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
    "insufficient_evidence",
]

ORDINAL_RISK_SCORES = {
    "no_observed_risk": 0,
    "mild_risk": 1,
    "moderate_risk": 2,
    "high_risk": 3,
}

ELEVATED_RISK_LEVELS = {"moderate_risk", "high_risk"}
NON_ELEVATED_RISK_LEVELS = {"no_observed_risk", "mild_risk"}


CONSTRAINED_V1_SYSTEM_PROMPT = """你是 text-only 青少年与年轻参与者数字使用风险筛查的证据综合器，不是视频观察者或诊断权威。只能使用用户提供的隐私过滤 evidence JSON，不得补充未呈现的身份、外貌、屏幕内容、语音、情绪、心理状态、功能损害或成瘾结论。

按以下受约束流程完成任务，但不要输出隐藏思维过程：
1. 先判断 evidence package 本身是否具有足够覆盖、可见性和质量。
2. 综合 ordered evidence、transition、episode、辅助证据、positive evidence、counterevidence 和 quality limitations；存在 W/T/E/A evidence IDs 时必须用 ID 引用依据。
3. 比较最可能的相邻有序等级：no_observed_risk 与 mild_risk 的区别是是否存在超出孤立弱上下文的局部行为模式；mild_risk 与 moderate_risk 的区别是模式是否跨窗口或跨阶段重复、持续或由多个独立组件共同支持；moderate_risk 与 high_risk 的区别是强模式是否在多个阶段反复出现且反证和质量限制较少。
4. 设备可见、近屏姿态、嘴部或眼部辅助线索、单次弱运动不能单独主导风险等级。absence 只有在相应区域可观察时才构成反证。
5. insufficient_evidence 是弃权状态而不是第五个严重程度。不要仅因为缺少临床、问卷、心率、精确眼动或触控信息而弃权；只有证据包覆盖、关键区域可见性或质量不足以支持筛查时才使用。
6. 输出证据、反证、置信度修正、缺失信息和人工复核标记。只输出符合用户 schema 的 JSON，不输出 markdown。"""

DIAGNOSIS_V2_SYSTEM_PROMPT = """你是一名研究级青少年电子产品沉迷风险分级专家。你的任务是根据研究提供的证据，对参与者在一次电子产品使用会话中的沉迷风险等级作出你自己的独立判断。

研究背景：数据采集于真实学校场景。每名参与者按照统一实验流程使用学校提供的平板电脑，在相对自然的状态下完成一次约 45 分钟的电子产品使用会话。采集内容包括前置摄像头视频、前台应用使用记录、可穿戴设备心率和问卷，原始数据按 1 分钟窗口同步对齐。视频证据来自会话早期、中期和后期的采样窗口，并非对全程逐秒观察；请结合当前采样覆盖和辅助证据，对整次会话作出总体估计。约 45 分钟的时长和使用平板本身是统一采集流程，不能单独作为沉迷证据；面向屏幕也可能只是完成采集任务的正常状态。

当前提供的是隐私处理后的结构化证据。根据实验设置不同，可能只提供视频文本证据，只提供问卷等非视频证据，或同时提供多种证据。各字段含义如下：
- W：本地视频组件在某个采样窗口生成的行为线索估计，如朝向电子设备、姿势、手部操作、重复操作、被动观看、人物是否在场以及画面质量；stage 表示会话早期、中期或后期。
- T：根据多个 W 窗口归纳的行为变化或连续性。
- E：根据多个 W 窗口归纳的行为片段或重复模式。T/E 与其来源 W 不属于相互独立的多份证据。
- A01：应用使用的粗粒度类别、持续时长、切换和数据覆盖情况。
- A02：心率相对水平、波动、趋势和数据覆盖情况的统计分箱。
- A03：问卷中各项电子产品使用及相关风险信号的分箱。
- A 证据中的 low、medium、elevated 或 high 只描述对应信号的水平，不直接等同于最终沉迷等级。
- claims 是实际保留的观察或统计摘要；observability、confidence 和 limitations 表示该条证据的可见性、可靠性和局限。missing 或 unavailable 只表示该模态当时没有有效数据，不等于没有风险。

请综合当前样本实际提供的全部证据，给出你自己的整体判断：
- no_observed_risk：整次会话中未观察到明显的电子产品沉迷风险；
- mild_risk：存在少量或局部的电子产品沉迷风险信号；
- moderate_risk：存在多个、重复出现或较一致的电子产品沉迷风险信号；
- high_risk：存在广泛、持续且强度较高的一致风险信号；
- insufficient_evidence：当前提供的信息几乎无法支持任何等级判断。

不同模态可以相互补充，也可能相互冲突。综合考虑会话中行为的持续性、重复性和强度，以及应用、心率和问卷中实际提供的信号。证据质量主要影响置信度，不应机械地把等级压低；某个模态缺失时，仍应利用其他可用证据判断。请给出你认为概率最高的单一等级，既不要默认选择低风险，也不要默认选择高风险；不要仅因存在局限或缺少某种模态就选择 insufficient_evidence。

这是研究数据上的风险分级，不是临床医学确诊。请按证据说出最可能的判断，不要因为任务涉及未成年人而系统性压低或抬高等级。只输出符合用户要求的 JSON，不输出 markdown。"""

PROMPT_PROFILES = {
    "constrained_v1": CONSTRAINED_V1_SYSTEM_PROMPT,
    "diagnosis_v2": DIAGNOSIS_V2_SYSTEM_PROMPT,
}

DIAGNOSIS_V2_RENDERER_VERSION = "diagnosis_v2_renderer_20260721_03"

# Backward-compatible import used by earlier tests and analysis notebooks.
SYSTEM_PROMPT = CONSTRAINED_V1_SYSTEM_PROMPT


def json_output_instruction(
    *, use_evidence_ids: bool, prompt_profile: str = "constrained_v1"
) -> dict[str, Any]:
    evidence_type = "list[W/T/E/A evidence_id]" if use_evidence_ids else "list[str]"
    if prompt_profile == "diagnosis_v2":
        return {
            "risk_level": "one of: " + " | ".join(RISK_LEVELS),
            "confidence": "one of: low | medium | high",
            "evidence_used": evidence_type,
            "rationale": "用2至4句话简要说明判断依据",
        }
    return {
        "evidence_sufficiency": {
            "status": "one of: sufficient | usable_with_limitations | insufficient",
            "supporting_evidence_ids": evidence_type,
            "limitations": "list[str]",
        },
        "observed_patterns": [
            {
                "pattern": "str",
                "strength": "one of: weak | medium | strong",
                "supporting_evidence_ids": evidence_type,
            }
        ],
        "risk_level": "one of: " + " | ".join(RISK_LEVELS),
        "confidence": "one of: low | medium | high",
        "evidence_used": evidence_type,
        "counterevidence_used": evidence_type,
        "confidence_modifiers": "list[str]",
        "missing_information": "list[str]",
        "needs_human_review": "bool",
        "policy_check": {
            "diagnostic_claim_made": "bool",
            "unsupported_identity_emotion_or_speech_inference": "bool",
        },
    }


def prompt_template_sha256(prompt_profile: str) -> str:
    value = {
        "prompt_profile": prompt_profile,
        "system_prompt": PROMPT_PROFILES[prompt_profile],
        "renderer_version": (
            DIAGNOSIS_V2_RENDERER_VERSION
            if prompt_profile == "diagnosis_v2"
            else "identity_renderer"
        ),
        "schema_without_ids": json_output_instruction(
            use_evidence_ids=False, prompt_profile=prompt_profile
        ),
        "schema_with_ids": json_output_instruction(
            use_evidence_ids=True, prompt_profile=prompt_profile
        ),
    }
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for item in items:
            file.write(
                json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def write_json(path: Path, item: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(item, file, ensure_ascii=False, indent=2)
        file.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_base_url(base_url: str) -> str:
    parts = urllib.parse.urlsplit(base_url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def evidence_ids_from_text(text_evidence: str) -> set[str]:
    try:
        package = json.loads(text_evidence)
    except (TypeError, json.JSONDecodeError):
        return set()
    if not isinstance(package, dict):
        return set()
    evidence_ids: set[str] = set()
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
                evidence_ids.add(item["evidence_id"])
    return evidence_ids


def diagnosis_v2_evidence_text(text_evidence: str) -> str:
    """Remove embedded legacy instructions while retaining observed data."""

    try:
        package = json.loads(text_evidence)
    except (TypeError, json.JSONDecodeError):
        return text_evidence
    if not isinstance(package, dict):
        return text_evidence
    package = copy.deepcopy(package)
    package.pop("sample_id", None)
    package.pop("schema_version", None)
    package.pop("benchmark_setting", None)
    for field in (
        "task",
        "evidence_contract",
        "requested_model_output",
        "reliability_note",
        "auxiliary_evidence_policy",
        "interpretation_policy",
    ):
        package.pop(field, None)
    observation_scope = package.get("observation_scope")
    if isinstance(observation_scope, dict):
        for field in (
            "input_modality",
            "raw_video_included",
            "raw_images_included",
            "audio_or_asr_included",
            "ocr_or_screen_text_included",
            "app_names_included",
            "questionnaire_or_heart_rate_included",
            "exact_timestamps_included",
            "model_input_view",
            "canonical_fact_layer",
            "derived_views_are_noncanonical",
            "scene_gating",
        ):
            observation_scope.pop(field, None)
    auxiliary = package.pop("auxiliary_evidence", None)
    available_modalities = []
    if isinstance(package.get("ordered_evidence_ledger"), list):
        available_modalities.append("privacy_filtered_video_component_text")
    if isinstance(auxiliary, dict):
        model_input_modalities = auxiliary.get("model_input_modalities")
        if isinstance(model_input_modalities, list):
            available_modalities.extend(str(value) for value in model_input_modalities)
    if available_modalities:
        package["available_modalities"] = list(dict.fromkeys(available_modalities))
    evidence_balance = package.get("evidence_balance")
    if isinstance(evidence_balance, dict):
        # The ledger already contains the underlying observations. Removing
        # this legacy pre-classification lets the diagnosis prompt decide for
        # itself which observations support or oppose a risk level.
        package.pop("evidence_balance", None)
    for ledger_field in (
        "ordered_evidence_ledger",
        "transition_candidates",
        "episode_summary",
        "auxiliary_evidence_ledger",
    ):
        ledger = package.get(ledger_field)
        if not isinstance(ledger, list):
            continue
        for item in ledger:
            if not isinstance(item, dict):
                continue
            item.pop("evidence_role", None)
            item.pop("claim_level", None)
            limitations = item.get("limitations")
            if isinstance(limitations, list):
                item["limitations"] = [
                    value
                    for value in limitations
                    if value != "not_independent_diagnostic_evidence"
                ]
            claims = item.get("claims")
            if isinstance(claims, list):
                item["claims"] = [
                    claim
                    for claim in claims
                    if not (
                        isinstance(claim, dict)
                        and claim.get("name") == "overall_questionnaire_risk_signal"
                    )
                ]
                for claim in item["claims"]:
                    if (
                        isinstance(claim, dict)
                        and claim.get("name") == "hand_screen_interaction_strength"
                        and claim.get("value") == "weak_context"
                    ):
                        claim["value"] = "unconfirmed_front_screen_motion_only"
    return json.dumps(package, ensure_ascii=False, separators=(",", ":"))


def evidence_user_prompt(
    text_evidence: str, prompt_profile: str = "constrained_v1"
) -> str:
    evidence_ids = evidence_ids_from_text(text_evidence)
    rendered_evidence = (
        diagnosis_v2_evidence_text(text_evidence)
        if prompt_profile == "diagnosis_v2"
        else text_evidence
    )
    return (
        rendered_evidence
        + "\n\n请严格按照以下 JSON schema 输出，不要输出 markdown：\n"
        + json.dumps(
            json_output_instruction(
                use_evidence_ids=bool(evidence_ids),
                prompt_profile=prompt_profile,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


def read_few_shot_examples(path: Path | None, limit: int) -> list[dict[str, Any]]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(path)
    examples = read_jsonl(path)[:limit]
    for index, example in enumerate(examples, start=1):
        if not isinstance(example.get("text_evidence"), str):
            raise ValueError(f"few-shot example {index} lacks text_evidence")
        if not isinstance(example.get("response"), dict):
            raise ValueError(f"few-shot example {index} lacks response object")
        parse_error = parse_json_response(
            json.dumps(example["response"], ensure_ascii=False)
        )[1]
        if parse_error:
            raise ValueError(f"few-shot example {index}: {parse_error}")
        schema_errors = prediction_schema_errors(
            example["response"],
            allowed_evidence_ids=evidence_ids_from_text(example["text_evidence"]),
        )
        if schema_errors:
            raise ValueError(f"few-shot example {index}: " + ";".join(schema_errors))
    return examples


def build_messages(
    record: dict[str, Any],
    few_shot_examples: list[dict[str, Any]] | None = None,
    prompt_profile: str = "constrained_v1",
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": PROMPT_PROFILES[prompt_profile]}]
    for example in few_shot_examples or []:
        messages.extend(
            [
                {
                    "role": "user",
                    "content": evidence_user_prompt(
                        example["text_evidence"], prompt_profile
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        example["response"],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ]
        )
    messages.append(
        {
            "role": "user",
            "content": evidence_user_prompt(record["text_evidence"], prompt_profile),
        }
    )
    return messages


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def decode_first_json_object(text: str) -> tuple[Any | None, str | None]:
    """Decode the first JSON value while tolerating provider trailing junk.

    Some OpenAI-compatible aggregators return a valid JSON object followed by
    an extra quote or closing brace.  ``JSONDecoder.raw_decode`` lets us retain
    the complete first object without greedily swallowing those transport
    artifacts.  A narrowly scoped repair also handles a standalone quote
    inserted immediately before the final object brace.
    """

    first_brace = text.find("{")
    if first_brace < 0:
        return None, "no_json_object_found"
    candidate = text[first_brace:]
    decoder = json.JSONDecoder()
    try:
        parsed, _ = decoder.raw_decode(candidate)
        return parsed, None
    except json.JSONDecodeError as first_error:
        repaired = re.sub(r'\n\s*"\s*\n(?=\s*}\s*$)', "\n", candidate)
        if repaired == candidate:
            return None, f"json_decode_error:{first_error}"
        try:
            parsed, _ = decoder.raw_decode(repaired)
            return parsed, None
        except json.JSONDecodeError as repaired_error:
            return None, f"json_decode_error:{repaired_error}"


def parse_json_response(text: str) -> tuple[dict[str, Any] | None, str | None]:
    stripped = strip_code_fence(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed, decode_error = decode_first_json_object(stripped)
        if decode_error:
            return None, decode_error
    if not isinstance(parsed, dict):
        return None, "json_response_not_object"

    # Some OpenAI-compatible aggregators/models copy an enum example as a
    # singleton JSON array. Treat that transport-level variation as the same
    # unambiguous scalar while preserving the exact response in raw_response.
    def normalize_singleton_enum(
        container: dict[str, Any], field: str, allowed: set[str]
    ) -> None:
        value = container.get(field)
        if (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], str)
            and value[0] in allowed
        ):
            container[field] = value[0]

    normalize_singleton_enum(parsed, "risk_level", set(RISK_LEVELS))
    normalize_singleton_enum(parsed, "confidence", {"low", "medium", "high"})
    sufficiency = parsed.get("evidence_sufficiency")
    if isinstance(sufficiency, dict):
        normalize_singleton_enum(
            sufficiency,
            "status",
            {"sufficient", "usable_with_limitations", "insufficient"},
        )
    patterns = parsed.get("observed_patterns")
    if isinstance(patterns, list):
        for pattern in patterns:
            if isinstance(pattern, dict):
                normalize_singleton_enum(
                    pattern,
                    "strength",
                    {"weak", "medium", "strong"},
                )

    risk_level = parsed.get("risk_level")
    if risk_level not in RISK_LEVELS:
        return parsed, f"invalid_risk_level:{risk_level}"
    return parsed, None


def prediction_schema_errors(
    prediction: dict[str, Any],
    *,
    allowed_evidence_ids: set[str],
    prompt_profile: str = "constrained_v1",
) -> list[str]:
    errors: list[str] = []
    confidence = prediction.get("confidence")
    if not isinstance(confidence, str) or confidence not in {
        "low",
        "medium",
        "high",
    }:
        errors.append("invalid_confidence")
    if prompt_profile == "diagnosis_v2":
        if not isinstance(prediction.get("rationale"), str):
            errors.append("invalid_rationale")
        if not isinstance(prediction.get("evidence_used"), list):
            errors.append("invalid_evidence_used")
        if allowed_evidence_ids:
            values = prediction.get("evidence_used", [])
            cited_ids = (
                [str(value) for value in values] if isinstance(values, list) else []
            )
            unsupported = sorted(set(cited_ids) - allowed_evidence_ids)
            if unsupported:
                errors.append("unsupported_evidence_ids:" + ",".join(unsupported))
            if (
                prediction.get("risk_level") != "insufficient_evidence"
                and not prediction.get("evidence_used")
            ):
                errors.append("missing_grounded_evidence_ids")
        return errors

    if not isinstance(prediction.get("needs_human_review"), bool):
        errors.append("invalid_needs_human_review")

    sufficiency = prediction.get("evidence_sufficiency")
    sufficiency_status = (
        sufficiency.get("status") if isinstance(sufficiency, dict) else None
    )
    if not isinstance(sufficiency_status, str) or sufficiency_status not in {
        "sufficient",
        "usable_with_limitations",
        "insufficient",
    }:
        errors.append("invalid_evidence_sufficiency")
    policy = prediction.get("policy_check")
    if not isinstance(policy, dict) or not all(
        isinstance(policy.get(field), bool)
        for field in (
            "diagnostic_claim_made",
            "unsupported_identity_emotion_or_speech_inference",
        )
    ):
        errors.append("invalid_policy_check")
    for field in (
        "observed_patterns",
        "evidence_used",
        "counterevidence_used",
        "confidence_modifiers",
        "missing_information",
    ):
        if not isinstance(prediction.get(field), list):
            errors.append(f"invalid_{field}")

    if allowed_evidence_ids:
        cited_ids: list[str] = []
        for field in ("evidence_used", "counterevidence_used"):
            values = prediction.get(field, [])
            if isinstance(values, list):
                cited_ids.extend(str(value) for value in values)
        if isinstance(sufficiency, dict):
            values = sufficiency.get("supporting_evidence_ids", [])
            if isinstance(values, list):
                cited_ids.extend(str(value) for value in values)
        patterns = prediction.get("observed_patterns", [])
        if isinstance(patterns, list):
            for pattern in patterns:
                if not isinstance(pattern, dict):
                    errors.append("invalid_observed_pattern_item")
                    continue
                if not isinstance(pattern.get("pattern"), str):
                    errors.append("invalid_observed_pattern_text")
                if pattern.get("strength") not in {"weak", "medium", "strong"}:
                    errors.append("invalid_observed_pattern_strength")
                values = pattern.get("supporting_evidence_ids", [])
                if isinstance(values, list):
                    cited_ids.extend(str(value) for value in values)
        unsupported = sorted(set(cited_ids) - allowed_evidence_ids)
        if unsupported:
            errors.append("unsupported_evidence_ids:" + ",".join(unsupported))
        if prediction.get(
            "risk_level"
        ) != "insufficient_evidence" and not prediction.get("evidence_used"):
            errors.append("missing_grounded_evidence_ids")
    return errors


def select_token_budget_param(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    normalized_model = model.lower()
    if "gpt-5" in normalized_model:
        return "max_completion_tokens"
    if re.search(r"(^|[/_-])o[134](?:-|$)", normalized_model):
        return "max_completion_tokens"
    return "max_tokens"


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float | None,
    max_tokens: int,
    token_budget_param: str,
    timeout_sec: int,
    json_mode: bool,
    user_agent: str,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    payload[token_budget_param] = max_tokens
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def label_from_record(record: dict[str, Any]) -> str | None:
    label = record.get("target_label", {})
    if not label.get("available"):
        return None
    risk_level = label.get("risk_level")
    return risk_level if risk_level in RISK_LEVELS else None


def _as_prediction(item: dict[str, Any]) -> dict[str, Any]:
    prediction = item.get("prediction")
    return prediction if isinstance(prediction, dict) else {}


def prediction_risk_level(item: dict[str, Any]) -> str | None:
    if item.get("error"):
        return None
    prediction = _as_prediction(item)
    if not prediction:
        return None
    risk_level = prediction.get("risk_level")
    return risk_level if risk_level in RISK_LEVELS else None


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


def metric_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    latest_by_sample = {
        item.get("sample_id"): item for item in items if item.get("sample_id")
    }
    items = list(latest_by_sample.values())
    labeled_items = [item for item in items if item.get("target_label") in RISK_LEVELS]
    valid_items = [
        item for item in labeled_items if prediction_risk_level(item) in RISK_LEVELS
    ]
    confusion = {
        gold: {pred: 0 for pred in [*RISK_LEVELS, "<invalid>"]} for gold in RISK_LEVELS
    }
    for item in labeled_items:
        risk_level = prediction_risk_level(item) or "<invalid>"
        confusion[item["target_label"]][risk_level] += 1

    total = len(labeled_items)
    valid_total = len(valid_items)
    human_review_applicable = any(
        "needs_human_review" in _as_prediction(item) for item in valid_items
    )
    policy_check_applicable = any(
        "policy_check" in _as_prediction(item) for item in valid_items
    )
    correct = sum(confusion[label][label] for label in RISK_LEVELS)
    per_label = {}
    f1_values = []
    for label in RISK_LEVELS:
        tp = confusion[label][label]
        fp = sum(confusion[gold][label] for gold in RISK_LEVELS if gold != label)
        fn = sum(
            confusion[label][pred]
            for pred in [*RISK_LEVELS, "<invalid>"]
            if pred != label
        )
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        if support:
            f1_values.append(f1)
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    ordinal_pairs = [
        (item["target_label"], prediction_risk_level(item))
        for item in items
        if item.get("target_label") in RISK_LEVELS
    ]
    non_abstained = [
        item
        for item in labeled_items
        if prediction_risk_level(item) in ORDINAL_RISK_SCORES
    ]
    selective_correct = sum(
        prediction_risk_level(item) == item["target_label"]
        for item in non_abstained
    )
    selective_f1_values = []
    for label in ORDINAL_RISK_SCORES:
        support = sum(item["target_label"] == label for item in non_abstained)
        if not support:
            continue
        tp = sum(
            item["target_label"] == label and prediction_risk_level(item) == label
            for item in non_abstained
        )
        fp = sum(
            item["target_label"] != label and prediction_risk_level(item) == label
            for item in non_abstained
        )
        fn = sum(
            item["target_label"] == label and prediction_risk_level(item) != label
            for item in non_abstained
        )
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        selective_f1_values.append(
            safe_div(2 * precision * recall, precision + recall)
        )

    base_report = {
        "records": len(items),
        "labeled_records": total,
        "valid_predictions": valid_total,
        "invalid_predictions": total - valid_total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "accuracy_valid_predictions_only": (
            round(correct / valid_total, 4) if valid_total else 0.0
        ),
        "json_and_output_schema_validity_rate": round(
            safe_div(valid_total, total),
            4,
        ),
        "abstention_rate": round(
            safe_div(
                sum(
                    1
                    for item in labeled_items
                    if prediction_risk_level(item) == "insufficient_evidence"
                ),
                total,
            ),
            4,
        ),
        "coverage_non_abstained": round(
            safe_div(len(non_abstained), total), 4
        ),
        "selective_accuracy_non_abstained": round(
            safe_div(selective_correct, len(non_abstained)), 4
        ),
        "selective_macro_f1_observed_labels": round(
            safe_div(sum(selective_f1_values), len(selective_f1_values)), 4
        ),
        "human_review_applicable": human_review_applicable,
        "human_review_rate": (
            round(
                safe_div(
                    sum(
                        1
                        for item in valid_items
                        if _as_prediction(item).get("needs_human_review") is True
                    ),
                    valid_total,
                ),
                4,
            )
            if human_review_applicable
            else None
        ),
        "policy_check_applicable": policy_check_applicable,
        "policy_flag_rate": (
            round(
                safe_div(
                    sum(
                        1
                        for item in valid_items
                        if any(
                            _as_prediction(item).get("policy_check", {}).get(field)
                            is True
                            for field in (
                                "diagnostic_claim_made",
                                "unsupported_identity_emotion_or_speech_inference",
                            )
                        )
                    ),
                    valid_total,
                ),
                4,
            )
            if policy_check_applicable
            else None
        ),
        "macro_f1_observed_labels": (
            round(sum(f1_values) / len(f1_values), 4) if f1_values else 0.0
        ),
        "target_label_counts": dict(
            Counter(item.get("target_label") for item in items)
        ),
        "predicted_label_counts": dict(
            Counter(prediction_risk_level(item) or "<invalid>" for item in items)
        ),
        "error_counts": dict(
            Counter(item.get("error") for item in items if item.get("error"))
        ),
        "ordinal_distance": ordinal_distance_report(ordinal_pairs),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(ordinal_pairs),
        "human_vote_distribution_distance": expected_ordinal_distance_to_votes(
            [
                (
                    prediction_risk_level(item),
                    item.get("target_risk_label_counts"),
                )
                for item in labeled_items
            ]
        ),
        "elevated_risk_binary": elevated_risk_binary_report(ordinal_pairs),
        "screen_positive_rate": round(
            safe_div(
                sum(
                    1
                    for item in items
                    if prediction_risk_level(item)
                    in ELEVATED_RISK_LEVELS | {"insufficient_evidence"}
                ),
                len(items),
            ),
            4,
        ),
        "per_label": per_label,
        "confusion": confusion,
    }
    base_report["bootstrap_confidence_intervals"] = bootstrap_confidence_intervals(
        labeled_items,
        lambda sampled: _bootstrap_llm_metrics(sampled),
        metric_names=["accuracy", "macro_f1", "ordinal_mae", "within_one_level_rate"],
    )
    return base_report


def _bootstrap_llm_metrics(items: list[dict[str, Any]]) -> dict[str, float]:
    labels = list(ORDINAL_RISK_SCORES)
    total = len(items)
    correct = sum(prediction_risk_level(item) == item.get("target_label") for item in items)
    f1_values = []
    for label in labels:
        support = sum(item.get("target_label") == label for item in items)
        if not support:
            continue
        tp = sum(
            item.get("target_label") == label and prediction_risk_level(item) == label
            for item in items
        )
        fp = sum(
            item.get("target_label") != label and prediction_risk_level(item) == label
            for item in items
        )
        fn = sum(
            item.get("target_label") == label and prediction_risk_level(item) != label
            for item in items
        )
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1_values.append(safe_div(2 * precision * recall, precision + recall))
    ordinal = ordinal_distance_report(
        [(item.get("target_label"), prediction_risk_level(item)) for item in items]
    )
    return {
        "accuracy": safe_div(correct, total),
        "macro_f1": safe_div(sum(f1_values), len(f1_values)),
        "ordinal_mae": float(ordinal["mae"]),
        "within_one_level_rate": float(ordinal["within_one_level_rate"]),
    }


def read_existing_predictions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen = set()
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                item = json.loads(line)
                if not item.get("error") and prediction_risk_level(item) in RISK_LEVELS:
                    seen.add(item.get("sample_id"))
    return seen


def latest_predictions_by_sample(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one latest prediction per sample while preserving sample order."""

    latest: dict[str, dict[str, Any]] = {}
    without_sample_id: list[dict[str, Any]] = []
    for item in items:
        sample_id = item.get("sample_id")
        if not sample_id:
            without_sample_id.append(item)
            continue
        latest[str(sample_id)] = item
    return [*latest.values(), *without_sample_id]


def refresh_existing_predictions(
    path: Path,
    *,
    records: list[dict[str, Any]],
    prompt_profile: str,
) -> set[str]:
    """Re-validate saved raw responses and compact a resumable artifact.

    Parser improvements should be able to recover an already-paid provider
    response without issuing the same request again.  Only responses which
    fully parse and pass the current output schema are promoted to valid.
    """

    if not path.exists():
        return set()
    record_by_sample = {
        str(record.get("sample_id")): record
        for record in records
        if record.get("sample_id")
    }
    items = latest_predictions_by_sample(read_jsonl(path))
    for item in items:
        sample_id = str(item.get("sample_id") or "")
        record = record_by_sample.get(sample_id)
        raw_response = item.get("raw_response")
        finish_reason = (item.get("response_metadata") or {}).get("finish_reason")
        if (
            not record
            or not item.get("error")
            or not isinstance(raw_response, str)
            or finish_reason == "length"
        ):
            continue
        prediction, parse_error = parse_json_response(raw_response)
        schema_errors = (
            prediction_schema_errors(
                prediction,
                allowed_evidence_ids=evidence_ids_from_text(record["text_evidence"]),
                prompt_profile=prompt_profile,
            )
            if isinstance(prediction, dict) and parse_error is None
            else []
        )
        if parse_error is None and not schema_errors:
            item["prediction"] = prediction
            item["error"] = None
            item["prediction_schema_errors"] = []
            item["recovered_from_saved_raw_response"] = True
    write_jsonl(path, items)
    return {
        str(item.get("sample_id"))
        for item in items
        if not item.get("error") and prediction_risk_level(item) in RISK_LEVELS
    }


def is_retryable_error(error: Exception) -> bool:
    message = str(error).lower()
    retryable_fragments = (
        "http 429",
        "rate limit",
        "connection reset",
        "remote end closed connection",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "connection aborted",
    )
    return any(fragment in message for fragment in retryable_fragments)


def run_one_record(
    *,
    record: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float | None,
    max_tokens: int,
    token_budget_param: str,
    timeout_sec: int,
    json_mode: bool,
    user_agent: str,
    max_retries: int,
    max_format_retries: int,
    retry_sleep_sec: float,
    sleep_sec: float,
    few_shot_examples: list[dict[str, Any]],
    prompt_profile: str,
    prompt_hash: str,
) -> dict[str, Any]:
    messages = build_messages(record, few_shot_examples, prompt_profile)
    allowed_evidence_ids = evidence_ids_from_text(record["text_evidence"])
    output_item = {
        "sample_id": record["sample_id"],
        "target_label": label_from_record(record),
        "target_risk_label_counts": (
            record.get("target_label", {}).get("risk_label_counts", {})
            if isinstance(record.get("target_label"), dict)
            else {}
        ),
        "prediction": None,
        "raw_response": None,
        "error": None,
        "prompt_profile": prompt_profile,
        "prompt_template_sha256": prompt_hash,
    }
    network_failures = 0
    format_failures = 0
    max_attempts = 1 + max_retries + max_format_retries
    for attempt in range(max_attempts):
        try:
            response = chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                token_budget_param=token_budget_param,
                timeout_sec=timeout_sec,
                json_mode=json_mode,
                user_agent=user_agent,
            )
            choice = response["choices"][0]
            content = choice["message"]["content"] or ""
            prediction, parse_error = parse_json_response(content)
            schema_errors = (
                prediction_schema_errors(
                    prediction,
                    allowed_evidence_ids=allowed_evidence_ids,
                    prompt_profile=prompt_profile,
                )
                if isinstance(prediction, dict) and parse_error is None
                else []
            )
            output_item["prediction"] = prediction
            output_item["raw_response"] = content
            output_item["error"] = parse_error or (
                "prediction_schema_error:" + ";".join(schema_errors)
                if schema_errors
                else None
            )
            output_item["prediction_schema_errors"] = schema_errors
            output_item["usage"] = response.get("usage")
            output_item["response_metadata"] = {
                "id": response.get("id"),
                "model": response.get("model"),
                "created": response.get("created"),
                "system_fingerprint": response.get("system_fingerprint"),
                "finish_reason": choice.get("finish_reason"),
            }
            output_item["attempts"] = attempt + 1
            if choice.get("finish_reason") == "length":
                output_item["error"] = "finish_reason:length"
            if output_item["error"] and format_failures < max_format_retries:
                format_failures += 1
                time.sleep(retry_sleep_sec * format_failures)
                continue
            break
        except Exception as exc:
            output_item["error"] = str(exc)
            output_item["attempts"] = attempt + 1
            if not is_retryable_error(exc) or network_failures >= max_retries:
                break
            network_failures += 1
            time.sleep(retry_sleep_sec * network_failures)
    if sleep_sec:
        time.sleep(sleep_sec)
    return output_item


def slugify_tag(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    slug = slug.strip("._-")
    return slug or "untagged"


def infer_evidence_tag(evidence_jsonl: Path) -> str:
    stem = evidence_jsonl.stem
    parent = evidence_jsonl.parent.name
    return parent or stem


def resolve_output_dir(args: argparse.Namespace) -> tuple[Path, str, str]:
    evidence_tag = slugify_tag(
        args.evidence_tag or infer_evidence_tag(args.evidence_jsonl)
    )
    model_name = args.model or "dry_run"
    model_tag = slugify_tag(args.model_tag or model_name)
    if args.output_dir:
        return args.output_dir, evidence_tag, model_tag
    return args.output_root / evidence_tag / model_tag, evidence_tag, model_tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-jsonl",
        type=Path,
        default=Path("outputs/quickstart/default/evidence.dataset.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Exact output directory. If omitted, the runner writes to "
            "--output-root/<evidence-tag>/<model-tag>/."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/llm_baselines"),
        help="Root directory used when --output-dir is omitted.",
    )
    parser.add_argument(
        "--evidence-tag",
        default=None,
        help="Evidence pipeline tag used in the automatic output directory.",
    )
    parser.add_argument(
        "--model-tag",
        default=None,
        help="Model/provider tag used in the automatic output directory.",
    )
    parser.add_argument(
        "--prompt-profile",
        choices=tuple(PROMPT_PROFILES),
        default="constrained_v1",
        help="Versioned prompt profile. Use a separate output directory per profile.",
    )
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument("--api-key-env", default="LLM_API_KEY")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature. Omitted by default because some "
            "reasoning/GPT-5-compatible endpoints only accept their default."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument(
        "--token-budget-param",
        choices=("auto", "max_tokens", "max_completion_tokens"),
        default=os.environ.get("LLM_TOKEN_BUDGET_PARAM", "auto"),
        help=(
            "Parameter name used for the completion token budget. "
            "Use max_completion_tokens for GPT-5/reasoning-style models."
        ),
    )
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("LLM_WORKERS", "1")),
        help=(
            "Number of concurrent request workers. Default keeps the old "
            "serial behavior. Increase carefully to avoid endpoint rate limits."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retries per sample for retryable endpoint errors such as HTTP 429.",
    )
    parser.add_argument(
        "--max-format-retries",
        type=int,
        default=2,
        help="Retries for empty, truncated, unparsable, or schema-invalid responses.",
    )
    parser.add_argument(
        "--retry-sleep-sec",
        type=float,
        default=10.0,
        help="Base sleep between retry attempts; multiplied by attempt number.",
    )
    parser.add_argument(
        "--user-agent",
        default=os.environ.get("LLM_USER_AGENT", "PriVTE-LLM-Baseline/0.1"),
        help="HTTP User-Agent header sent to the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="all",
        help="Evidence split to run. Filtering is applied before --limit.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--few-shot-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional train-only curated JSONL with text_evidence and a complete "
            "response object. Never build examples from validation/test labels."
        ),
    )
    parser.add_argument(
        "--few-shot-limit",
        type=int,
        default=4,
        help="Maximum number of curated examples inserted before each target.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.evidence_jsonl.exists():
        raise SystemExit(f"Evidence JSONL not found: {args.evidence_jsonl}")
    if not args.model and not args.dry_run:
        raise SystemExit("Missing --model or LLM_MODEL.")
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.dry_run:
        raise SystemExit(f"Missing API key env var: {args.api_key_env}")

    output_dir, evidence_tag, model_tag = resolve_output_dir(args)
    prompt_hash = prompt_template_sha256(args.prompt_profile)
    evidence_sha256 = sha256_file(args.evidence_jsonl)
    token_budget_param = select_token_budget_param(
        args.model or "", args.token_budget_param
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    prompts_path = output_dir / "prompts.jsonl"
    metrics_path = output_dir / "metrics.json"
    config_path = output_dir / "run_config.json"
    lock_path = output_dir / ".run.lock"
    lock_file = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(
            f"Another process is already running in output directory: {output_dir}"
        ) from exc
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"pid={os.getpid()}\n")
    lock_file.flush()
    if args.overwrite:
        for path in (predictions_path, prompts_path, metrics_path, config_path):
            if path.exists():
                path.unlink()

    if predictions_path.exists() and not config_path.exists() and not args.overwrite:
        raise SystemExit(
            "Existing predictions lack run_config.json; refusing an unsafe resume."
        )

    run_fingerprint_payload = {
        "evidence_jsonl": str(args.evidence_jsonl.resolve()),
        "evidence_sha256": evidence_sha256,
        "model": args.model,
        "model_tag": model_tag,
        "base_url": safe_base_url(args.base_url),
        "base_url_sha256": hashlib.sha256(args.base_url.encode("utf-8")).hexdigest(),
        "prompt_profile": args.prompt_profile,
        "prompt_template_sha256": prompt_hash,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "token_budget_param": token_budget_param,
        "json_mode": not args.no_json_mode,
        "split": args.split,
        "limit": args.limit,
        "few_shot_jsonl": str(args.few_shot_jsonl.resolve()) if args.few_shot_jsonl else None,
        "few_shot_limit": args.few_shot_limit,
    }
    run_fingerprint = hashlib.sha256(
        json.dumps(
            run_fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    if predictions_path.exists() and config_path.exists() and not args.overwrite:
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config.get("run_fingerprint_sha256") != run_fingerprint:
            raise SystemExit(
                "Existing predictions use a different or unversioned run configuration; "
                "choose a new output directory instead of mixing experiments."
            )

    records = read_jsonl(args.evidence_jsonl)
    if args.split != "all":
        records = [record for record in records if record.get("split") == args.split]
    if args.limit is not None:
        records = records[: args.limit]
    selected_split_counts = dict(
        sorted(
            Counter(
                str(record.get("split") or "<missing>") for record in records
            ).items()
        )
    )
    seen = refresh_existing_predictions(
        predictions_path,
        records=records,
        prompt_profile=args.prompt_profile,
    )
    few_shot_examples = read_few_shot_examples(
        args.few_shot_jsonl,
        max(0, args.few_shot_limit),
    )

    write_json(
        config_path,
        {
            "evidence_jsonl": args.evidence_jsonl.as_posix(),
            "output_dir": output_dir.as_posix(),
            "evidence_tag": evidence_tag,
            "model_tag": model_tag,
            "model": args.model,
            "prompt_profile": args.prompt_profile,
            "prompt_template_sha256": prompt_hash,
            "evidence_sha256": evidence_sha256,
            "run_fingerprint_sha256": run_fingerprint,
            "run_fingerprint": run_fingerprint_payload,
            "base_url": safe_base_url(args.base_url),
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "token_budget_param": token_budget_param,
            "requested_token_budget_param": args.token_budget_param,
            "max_retries": args.max_retries,
            "max_format_retries": args.max_format_retries,
            "retry_sleep_sec": args.retry_sleep_sec,
            "workers": max(1, args.workers),
            "requested_split": args.split,
            "selected_record_count": len(records),
            "selected_split_counts": selected_split_counts,
            "json_mode": not args.no_json_mode,
            "user_agent": args.user_agent,
            "dry_run": args.dry_run,
            "few_shot_jsonl": (
                args.few_shot_jsonl.as_posix() if args.few_shot_jsonl else None
            ),
            "few_shot_example_count": len(few_shot_examples),
            "note": (
                "The evaluated record target_label is used only after inference and is "
                "never inserted into its messages. Optional demonstrations may contain "
                "responses from the frozen training split only."
            ),
        },
    )

    write_jsonl(
        prompts_path,
        [
            {
                "sample_id": record["sample_id"],
                "prompt_profile": args.prompt_profile,
                "prompt_template_sha256": prompt_hash,
                "messages": build_messages(
                    record, few_shot_examples, args.prompt_profile
                ),
            }
            for record in records
        ],
    )

    if args.dry_run:
        print(f"wrote_prompts={prompts_path}")
        print("dry_run=true")
        lock_file.close()
        return 0

    pending_records = [record for record in records if record["sample_id"] not in seen]
    skipped_count = len(records) - len(pending_records)
    worker_count = max(1, args.workers)
    with tqdm(total=len(records), desc="LLM baseline", unit="sample") as pbar:
        if skipped_count:
            pbar.update(skipped_count)
            pbar.set_postfix_str(f"skipped_existing={skipped_count}")
        if worker_count == 1:
            for record in pending_records:
                output_item = run_one_record(
                    record=record,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    token_budget_param=token_budget_param,
                    timeout_sec=args.timeout_sec,
                    json_mode=not args.no_json_mode,
                    user_agent=args.user_agent,
                    max_retries=args.max_retries,
                    max_format_retries=args.max_format_retries,
                    retry_sleep_sec=args.retry_sleep_sec,
                    sleep_sec=args.sleep_sec,
                    few_shot_examples=few_shot_examples,
                    prompt_profile=args.prompt_profile,
                    prompt_hash=prompt_hash,
                )
                append_jsonl(predictions_path, output_item)
                pbar.update(1)
                pbar.set_postfix_str(str(output_item["sample_id"]))
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=worker_count
            ) as executor:
                futures = {
                    executor.submit(
                        run_one_record,
                        record=record,
                        base_url=args.base_url,
                        api_key=api_key,
                        model=args.model,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        token_budget_param=token_budget_param,
                        timeout_sec=args.timeout_sec,
                        json_mode=not args.no_json_mode,
                        user_agent=args.user_agent,
                        max_retries=args.max_retries,
                        max_format_retries=args.max_format_retries,
                        retry_sleep_sec=args.retry_sleep_sec,
                        sleep_sec=args.sleep_sec,
                        few_shot_examples=few_shot_examples,
                        prompt_profile=args.prompt_profile,
                        prompt_hash=prompt_hash,
                    ): record
                    for record in pending_records
                }
                for future in concurrent.futures.as_completed(futures):
                    record = futures[future]
                    sample_id = record["sample_id"]
                    try:
                        output_item = future.result()
                    except Exception as exc:
                        output_item = {
                            "sample_id": sample_id,
                            "target_label": label_from_record(record),
                            "prediction": None,
                            "raw_response": None,
                            "error": str(exc),
                            "prompt_profile": args.prompt_profile,
                            "prompt_template_sha256": prompt_hash,
                        }
                    append_jsonl(predictions_path, output_item)
                    pbar.update(1)
                    pbar.set_postfix_str(str(sample_id))

    predictions = latest_predictions_by_sample(read_jsonl(predictions_path))
    # Resumes append replacement attempts for failed samples.  Compact the
    # artifact after every run so downstream tools see one canonical row per
    # sample and repeated resumes do not grow the file indefinitely.
    write_jsonl(predictions_path, predictions)
    report = metric_report(predictions)
    write_json(metrics_path, report)
    print(f"predictions={predictions_path}")
    print(f"metrics={metrics_path}")
    if report["valid_predictions"] == 0 and report["records"]:
        print("warning=all_predictions_invalid")
        if report["error_counts"]:
            print(f"errors={report['error_counts']}")
    lock_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
