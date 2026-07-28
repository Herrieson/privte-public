#!/usr/bin/env python3
"""Run trained tabular baselines with frozen participant-disjoint splits."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:  # Direct script-path execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.tabular.run_tabular_baseline import (
    ORDINAL_MAPS,
    RISK_LEVELS,
    Sample,
    evaluate_predictions,
    extract_auxiliary_features,
    extract_features,
    feature_names,
    is_numeric_feature,
    predict_rule,
    target_label,
)


SPLITS = {"train", "validation", "test"}


@dataclass
class FrozenSample:
    sample: Sample
    split: str


@dataclass
class RegressionStump:
    feature: int
    threshold: float
    left_value: float
    right_value: float


class FeatureEncoder:
    def __init__(self, names: list[str], *, max_categories: int = 48) -> None:
        self.names = names
        self.max_categories = max_categories
        self.numeric_stats: dict[str, tuple[float, float]] = {}
        self.categories: dict[str, list[str]] = {}
        self.output_names: list[str] = []

    @staticmethod
    def _numeric(name: str, value: Any) -> float:
        if name in ORDINAL_MAPS:
            return float(ORDINAL_MAPS[name].get(str(value), 0))
        if value in {None, ""}:
            return 0.0
        if isinstance(value, bool):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def fit(self, samples: list[Sample]) -> "FeatureEncoder":
        self.numeric_stats = {}
        self.categories = {}
        self.output_names = []
        for name in self.names:
            if is_numeric_feature(name) or name in ORDINAL_MAPS:
                values = np.asarray(
                    [self._numeric(name, sample.features.get(name)) for sample in samples],
                    dtype=float,
                )
                mean = float(values.mean()) if len(values) else 0.0
                std = float(values.std()) if len(values) else 1.0
                self.numeric_stats[name] = (mean, std if std > 1e-8 else 1.0)
                self.output_names.append(name)
                continue
            counts = Counter(str(sample.features.get(name, "<missing>")) for sample in samples)
            ordered = [
                value
                for value, _ in sorted(
                    counts.items(), key=lambda item: (-item[1], item[0])
                )[: self.max_categories]
            ]
            self.categories[name] = ordered
            self.output_names.extend(f"{name}={value}" for value in ordered)
            self.output_names.append(f"{name}=<other>")
        return self

    def transform(self, samples: list[Sample]) -> np.ndarray:
        matrix = np.zeros((len(samples), len(self.output_names)), dtype=float)
        offset = 0
        for name in self.names:
            if name in self.numeric_stats:
                mean, std = self.numeric_stats[name]
                matrix[:, offset] = [
                    (self._numeric(name, sample.features.get(name)) - mean) / std
                    for sample in samples
                ]
                offset += 1
                continue
            categories = self.categories[name]
            index = {value: position for position, value in enumerate(categories)}
            for row, sample in enumerate(samples):
                value = str(sample.features.get(name, "<missing>"))
                column = index.get(value, len(categories))
                matrix[row, offset + column] = 1.0
            offset += len(categories) + 1
        return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--features",
        choices=["quality_only", "core", "extended", "auxiliary"],
        default="extended",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_frozen_samples(path: Path, feature_mode: str) -> list[FrozenSample]:
    names = feature_names(feature_mode)
    result = []
    for record in read_jsonl(path):
        label = target_label(record)
        split = str(record.get("split") or "")
        if not label or split not in SPLITS:
            continue
        all_features = (
            extract_auxiliary_features(record)
            if feature_mode == "auxiliary"
            else extract_features(record)
        )
        result.append(
            FrozenSample(
                sample=Sample(
                    sample_id=str(record.get("sample_id") or ""),
                    label=label,
                    features={name: all_features.get(name, "") for name in names},
                    risk_label_counts=(record.get("target_label") or {}).get(
                        "risk_label_counts", {}
                    ),
                ),
                split=split,
            )
        )
    return result


def labels_array(samples: list[Sample]) -> np.ndarray:
    mapping = {label: index for index, label in enumerate(RISK_LEVELS)}
    return np.asarray([mapping[sample.label] for sample in samples], dtype=int)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(np.clip(shifted, -50, 50))
    return exp / exp.sum(axis=1, keepdims=True)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=len(RISK_LEVELS)).astype(float)
    weights = np.ones(len(y), dtype=float)
    for label_index, count in enumerate(counts):
        if count:
            weights[y == label_index] = len(y) / (len(RISK_LEVELS) * count)
    return weights


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2: float,
    class_weight: bool,
    learning_rate: float = 0.1,
    epochs: int = 700,
) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros((design.shape[1], len(RISK_LEVELS)), dtype=float)
    sample_weights = balanced_weights(y) if class_weight else np.ones(len(y))
    targets = np.eye(len(RISK_LEVELS))[y]
    for epoch in range(epochs):
        probabilities = softmax(design @ weights)
        error = (probabilities - targets) * sample_weights[:, None]
        gradient = design.T @ error / sample_weights.sum()
        gradient[1:] += l2 * weights[1:]
        step = learning_rate / math.sqrt(1 + epoch / 100)
        weights -= step * gradient
    return weights


def predict_logistic(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    return np.argmax(design @ weights, axis=1)


def candidate_thresholds(values: np.ndarray, max_bins: int = 8) -> np.ndarray:
    unique = np.unique(values)
    if len(unique) < 2:
        return np.asarray([], dtype=float)
    if len(unique) <= max_bins + 1:
        return (unique[:-1] + unique[1:]) / 2
    probabilities = np.linspace(0.1, 0.9, max_bins)
    return np.unique(np.quantile(values, probabilities))


def fit_regression_stump(
    x: np.ndarray,
    residual: np.ndarray,
    *,
    min_leaf: int,
) -> RegressionStump:
    best: tuple[float, RegressionStump] | None = None
    fallback = float(residual.mean()) if len(residual) else 0.0
    for feature in range(x.shape[1]):
        values = x[:, feature]
        for threshold in candidate_thresholds(values):
            left = values <= threshold
            left_count = int(left.sum())
            right_count = len(values) - left_count
            if left_count < min_leaf or right_count < min_leaf:
                continue
            left_value = float(residual[left].mean())
            right_value = float(residual[~left].mean())
            loss = float(
                ((residual[left] - left_value) ** 2).sum()
                + ((residual[~left] - right_value) ** 2).sum()
            )
            stump = RegressionStump(
                feature=feature,
                threshold=float(threshold),
                left_value=left_value,
                right_value=right_value,
            )
            if best is None or loss < best[0]:
                best = (loss, stump)
    return best[1] if best else RegressionStump(0, float("inf"), fallback, fallback)


def apply_stump(x: np.ndarray, stump: RegressionStump) -> np.ndarray:
    return np.where(
        x[:, stump.feature] <= stump.threshold,
        stump.left_value,
        stump.right_value,
    )


def fit_boosted_stumps(
    x: np.ndarray,
    y: np.ndarray,
    *,
    rounds: int,
    learning_rate: float,
    min_leaf: int,
) -> tuple[np.ndarray, list[list[RegressionStump]]]:
    counts = np.bincount(y, minlength=len(RISK_LEVELS)).astype(float) + 1.0
    prior = np.log(counts / counts.sum())
    logits = np.tile(prior, (len(x), 1))
    stages: list[list[RegressionStump]] = []
    targets = np.eye(len(RISK_LEVELS))[y]
    for _ in range(rounds):
        residuals = targets - softmax(logits)
        round_stumps = []
        for label_index in range(len(RISK_LEVELS)):
            stump = fit_regression_stump(
                x, residuals[:, label_index], min_leaf=min_leaf
            )
            logits[:, label_index] += learning_rate * apply_stump(x, stump)
            round_stumps.append(stump)
        stages.append(round_stumps)
    return prior, stages


def predict_boosted_stumps(
    x: np.ndarray,
    prior: np.ndarray,
    stages: list[list[RegressionStump]],
    *,
    learning_rate: float,
) -> np.ndarray:
    logits = np.tile(prior, (len(x), 1))
    for round_stumps in stages:
        for label_index, stump in enumerate(round_stumps):
            logits[:, label_index] += learning_rate * apply_stump(x, stump)
    return np.argmax(logits, axis=1)


def prediction_dict(samples: list[Sample], indices: np.ndarray) -> dict[str, str]:
    return {
        sample.sample_id: RISK_LEVELS[int(index)]
        for sample, index in zip(samples, indices, strict=True)
    }


def selection_score(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(metrics["macro_f1_observed_labels"]),
        -float(metrics["ordinal_distance"]["mae"]),
        float(metrics["quadratic_weighted_kappa"]["quadratic_weighted_kappa"]),
    )


def tune_logistic(
    train: list[Sample], validation: list[Sample], names: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    encoder = FeatureEncoder(names).fit(train)
    train_x, val_x = encoder.transform(train), encoder.transform(validation)
    train_y = labels_array(train)
    trials = []
    best = None
    for l2 in (0.001, 0.01, 0.1):
        for class_weight in (False, True):
            weights = fit_logistic(
                train_x, train_y, l2=l2, class_weight=class_weight
            )
            predictions = prediction_dict(
                validation, predict_logistic(val_x, weights)
            )
            metrics = evaluate_predictions(validation, predictions)
            trial = {
                "l2": l2,
                "class_weight_balanced": class_weight,
                "validation_metrics": metrics,
            }
            trials.append(trial)
            key = selection_score(metrics)
            if best is None or key > best[0]:
                best = (key, {"l2": l2, "class_weight_balanced": class_weight})
    assert best is not None
    return best[1], trials


def tune_boosting(
    train: list[Sample], validation: list[Sample], names: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    encoder = FeatureEncoder(names).fit(train)
    train_x, val_x = encoder.transform(train), encoder.transform(validation)
    train_y = labels_array(train)
    trials = []
    best = None
    for rounds in (20, 50):
        for learning_rate in (0.05, 0.1):
            for min_leaf in (8, 16):
                prior, stages = fit_boosted_stumps(
                    train_x,
                    train_y,
                    rounds=rounds,
                    learning_rate=learning_rate,
                    min_leaf=min_leaf,
                )
                predictions = prediction_dict(
                    validation,
                    predict_boosted_stumps(
                        val_x, prior, stages, learning_rate=learning_rate
                    ),
                )
                metrics = evaluate_predictions(validation, predictions)
                trial = {
                    "rounds": rounds,
                    "learning_rate": learning_rate,
                    "min_leaf": min_leaf,
                    "validation_metrics": metrics,
                }
                trials.append(trial)
                key = selection_score(metrics)
                if best is None or key > best[0]:
                    best = (
                        key,
                        {
                            "rounds": rounds,
                            "learning_rate": learning_rate,
                            "min_leaf": min_leaf,
                        },
                    )
    assert best is not None
    return best[1], trials


def train_and_test(
    train_validation: list[Sample],
    test: list[Sample],
    names: list[str],
    logistic_params: dict[str, Any],
    boosting_params: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    encoder = FeatureEncoder(names).fit(train_validation)
    train_x = encoder.transform(train_validation)
    test_x = encoder.transform(test)
    y = labels_array(train_validation)
    logistic = fit_logistic(
        train_x,
        y,
        l2=float(logistic_params["l2"]),
        class_weight=bool(logistic_params["class_weight_balanced"]),
    )
    prior, stages = fit_boosted_stumps(
        train_x,
        y,
        rounds=int(boosting_params["rounds"]),
        learning_rate=float(boosting_params["learning_rate"]),
        min_leaf=int(boosting_params["min_leaf"]),
    )
    majority = Counter(sample.label for sample in train_validation).most_common(1)[0][0]
    predictions = {
        "majority": {sample.sample_id: majority for sample in test},
        "transparent_fixed_rule": {
            sample.sample_id: predict_rule(sample.features)[0] for sample in test
        },
        "l2_multinomial_logistic": prediction_dict(
            test, predict_logistic(test_x, logistic)
        ),
        "gradient_boosted_stumps": prediction_dict(
            test,
            predict_boosted_stumps(
                test_x,
                prior,
                stages,
                learning_rate=float(boosting_params["learning_rate"]),
            ),
        ),
    }
    model_summary = {
        "encoded_feature_count": len(encoder.output_names),
        "logistic_parameters": logistic_params,
        "boosting_parameters": boosting_params,
        "boosting_stump_count": sum(len(stage) for stage in stages),
    }
    return predictions, model_summary


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_samples(args.evidence_jsonl, args.features)
    by_split = {
        split: [item.sample for item in frozen if item.split == split]
        for split in sorted(SPLITS)
    }
    if any(not by_split[split] for split in SPLITS):
        raise SystemExit(
            f"All frozen splits are required; counts={ {k: len(v) for k, v in by_split.items()} }"
        )
    names = feature_names(args.features)
    logistic_params, logistic_trials = tune_logistic(
        by_split["train"], by_split["validation"], names
    )
    boosting_params, boosting_trials = tune_boosting(
        by_split["train"], by_split["validation"], names
    )
    train_validation = by_split["train"] + by_split["validation"]
    predictions, model_summary = train_and_test(
        train_validation,
        by_split["test"],
        names,
        logistic_params,
        boosting_params,
    )
    report = {
        "schema_version": "privte_frozen_split_tabular_baselines.v1",
        "protocol": (
            "The transparent rule is fixed before test evaluation. Trained models "
            "fit on train, select hyperparameters on validation, refit on "
            "train+validation, and evaluate the immutable test split once."
        ),
        "feature_mode": args.features,
        "split_counts": {key: len(value) for key, value in by_split.items()},
        "selected_models": model_summary,
        "validation_search": {
            "l2_multinomial_logistic": logistic_trials,
            "gradient_boosted_stumps": boosting_trials,
        },
        "test_metrics": {
            method: evaluate_predictions(by_split["test"], method_predictions)
            for method, method_predictions in predictions.items()
        },
        "privacy_note": (
            "Models use privacy-filtered structured evidence only; labels are "
            "targets, never input features."
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as file:
        for sample in by_split["test"]:
            file.write(
                json.dumps(
                    {
                        "sample_id": sample.sample_id,
                        "target_label": sample.label,
                        **{
                            f"{method}_prediction": values[sample.sample_id]
                            for method, values in predictions.items()
                        },
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    print(json.dumps({"output_dir": str(args.output_dir), **model_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
