"""Shared ordinal and uncertain-label metrics for MDU-RiskBench."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Callable


ORDINAL_RISK_SCORES = {
    "no_observed_risk": 0,
    "mild_risk": 1,
    "moderate_risk": 2,
    "high_risk": 3,
}


def quadratic_weighted_kappa(
    pairs: list[tuple[str, str | None]],
) -> dict[str, Any]:
    labels = list(ORDINAL_RISK_SCORES)
    size = len(labels)
    observed = [[0 for _ in labels] for _ in labels]
    excluded = 0
    for gold, pred in pairs:
        if gold not in ORDINAL_RISK_SCORES or pred not in ORDINAL_RISK_SCORES:
            excluded += 1
            continue
        observed[ORDINAL_RISK_SCORES[gold]][ORDINAL_RISK_SCORES[pred]] += 1
    total = sum(sum(row) for row in observed)
    gold_marginal = [sum(row) for row in observed]
    pred_marginal = [sum(observed[i][j] for i in range(size)) for j in range(size)]
    denominator_scale = (size - 1) ** 2
    observed_weighted = sum(
        ((i - j) ** 2 / denominator_scale) * observed[i][j]
        for i in range(size)
        for j in range(size)
    )
    expected_weighted = sum(
        ((i - j) ** 2 / denominator_scale)
        * (gold_marginal[i] * pred_marginal[j] / total)
        for i in range(size)
        for j in range(size)
    ) if total else 0.0
    kappa = 1 - observed_weighted / expected_weighted if expected_weighted else 0.0
    return {
        "evaluated_records": total,
        "excluded_records": excluded,
        "quadratic_weighted_kappa": round(kappa, 4),
    }


def expected_ordinal_distance_to_votes(
    items: list[tuple[str | None, dict[str, Any] | None]],
) -> dict[str, Any]:
    distances = []
    excluded = 0
    for prediction, raw_counts in items:
        if prediction not in ORDINAL_RISK_SCORES or not isinstance(raw_counts, dict):
            excluded += 1
            continue
        counts = {
            str(label): float(count)
            for label, count in raw_counts.items()
            if str(label) in ORDINAL_RISK_SCORES
            and isinstance(count, int | float)
            and float(count) > 0
        }
        total = sum(counts.values())
        if not total:
            excluded += 1
            continue
        pred_score = ORDINAL_RISK_SCORES[prediction]
        distances.append(
            sum(
                abs(pred_score - ORDINAL_RISK_SCORES[label]) * count
                for label, count in counts.items()
            )
            / total
        )
    return {
        "evaluated_records": len(distances),
        "excluded_records": excluded,
        "mean_expected_ordinal_distance": round(
            sum(distances) / len(distances), 4
        ) if distances else 0.0,
    }


def bootstrap_confidence_intervals(
    items: list[Any],
    metric_fn: Callable[[list[Any]], dict[str, float]],
    *,
    metric_names: list[str],
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: str = "privte_participant_bootstrap_v1",
) -> dict[str, Any]:
    if not items or iterations <= 0:
        return {
            "iterations": max(iterations, 0),
            "confidence": confidence,
            "intervals": {},
        }
    seed_value = int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed_value)
    samples: dict[str, list[float]] = {name: [] for name in metric_names}
    for _ in range(iterations):
        resampled = [items[rng.randrange(len(items))] for _ in items]
        metrics = metric_fn(resampled)
        for name in metric_names:
            value = metrics.get(name)
            if isinstance(value, int | float):
                samples[name].append(float(value))

    alpha = (1 - confidence) / 2

    def percentile(values: list[float], probability: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        position = probability * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    return {
        "iterations": iterations,
        "confidence": confidence,
        "seed": seed,
        "unit": "participant_record",
        "intervals": {
            name: {
                "lower": round(percentile(values, alpha), 4),
                "upper": round(percentile(values, 1 - alpha), 4),
            }
            for name, values in samples.items()
            if values
        },
    }
