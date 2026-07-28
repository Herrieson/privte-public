#!/usr/bin/env python3
"""Run an order-aware positional-W baseline with frozen participant splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:  # Direct script-path execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.tabular.run_frozen_split_baselines import (  # noqa: E402
    fit_logistic,
    predict_logistic,
    prediction_dict,
    selection_score,
)
from experiments.tabular.run_tabular_baseline import (  # noqa: E402
    Sample,
    evaluate_predictions,
    target_label,
)


SPLITS = {"train", "validation", "test"}
MAX_WINDOWS = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def canonical_ledger(record: dict[str, Any]) -> list[dict[str, Any]]:
    package = record.get("llm_evidence_package")
    if isinstance(package, dict) and isinstance(
        package.get("ordered_evidence_ledger"), list
    ):
        return [
            item
            for item in package["ordered_evidence_ledger"]
            if isinstance(item, dict)
        ][:MAX_WINDOWS]
    return []


def claims(window: dict[str, Any]) -> dict[str, str]:
    result = {}
    for claim in window.get("claims", []):
        if isinstance(claim, dict) and claim.get("name") is not None:
            result[str(claim["name"])] = str(claim.get("value", "<missing>"))
    return result


def window_tokens(window: dict[str, Any], position: int) -> set[str]:
    prefix = f"P{position + 1:02d}"
    result = {
        f"{prefix}:stage={window.get('stage', '<missing>')}",
        f"{prefix}:role={window.get('evidence_role', '<missing>')}",
        f"{prefix}:observability={window.get('observability', '<missing>')}",
        f"{prefix}:confidence={window.get('confidence', '<missing>')}",
    }
    result.update(f"{prefix}:{name}={value}" for name, value in claims(window).items())
    result.update(
        f"{prefix}:limitation={value}" for value in window.get("limitations", [])
    )
    return result


class PositionalWEncoder:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}

    def fit(self, ledgers: list[list[dict[str, Any]]]) -> "PositionalWEncoder":
        counts = Counter(
            token
            for ledger in ledgers
            for position, window in enumerate(ledger)
            for token in window_tokens(window, position)
        )
        ordered = sorted(counts, key=lambda token: (-counts[token], token))
        self.vocabulary = {token: index for index, token in enumerate(ordered)}
        return self

    def transform(self, ledgers: list[list[dict[str, Any]]]) -> np.ndarray:
        matrix = np.zeros((len(ledgers), len(self.vocabulary) + MAX_WINDOWS), dtype=float)
        for row, ledger in enumerate(ledgers):
            for position, window in enumerate(ledger[:MAX_WINDOWS]):
                matrix[row, len(self.vocabulary) + position] = 1.0
                for token in window_tokens(window, position):
                    column = self.vocabulary.get(token)
                    if column is not None:
                        matrix[row, column] = 1.0
        return matrix


def load_samples(
    path: Path,
) -> dict[str, tuple[list[Sample], list[list[dict[str, Any]]]]]:
    result = {split: ([], []) for split in SPLITS}
    for record in read_jsonl(path):
        split = str(record.get("split") or "")
        label = target_label(record)
        if split not in SPLITS or not label:
            continue
        result[split][0].append(
            Sample(
                sample_id=str(record.get("sample_id") or ""),
                label=label,
                features={},
                risk_label_counts=(record.get("target_label") or {}).get(
                    "risk_label_counts", {}
                ),
            )
        )
        result[split][1].append(canonical_ledger(record))
    return result


def labels_array(samples: list[Sample]) -> np.ndarray:
    mapping = {
        label: index
        for index, label in enumerate(
            ["no_observed_risk", "mild_risk", "moderate_risk", "high_risk"]
        )
    }
    return np.asarray([mapping[sample.label] for sample in samples], dtype=int)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_data = load_samples(args.evidence_jsonl)
    counts = {split: len(split_data[split][0]) for split in SPLITS}
    if any(not counts[split] for split in SPLITS):
        raise SystemExit(f"All frozen splits are required; counts={counts}")

    train_samples, train_ledgers = split_data["train"]
    validation_samples, validation_ledgers = split_data["validation"]
    encoder = PositionalWEncoder().fit(train_ledgers)
    train_x = encoder.transform(train_ledgers)
    validation_x = encoder.transform(validation_ledgers)
    train_y = labels_array(train_samples)
    trials = []
    best = None
    for l2 in (0.001, 0.01, 0.1):
        for class_weight in (False, True):
            weights = fit_logistic(
                train_x,
                train_y,
                l2=l2,
                class_weight=class_weight,
                learning_rate=0.15,
                epochs=800,
            )
            predictions = prediction_dict(
                validation_samples, predict_logistic(validation_x, weights)
            )
            metrics = evaluate_predictions(validation_samples, predictions)
            trial = {
                "l2": l2,
                "class_weight_balanced": class_weight,
                "metrics": metrics,
            }
            trials.append(trial)
            key = selection_score(metrics)
            if best is None or key > best[0]:
                best = (key, trial)
    assert best is not None

    train_validation_samples = train_samples + validation_samples
    train_validation_ledgers = train_ledgers + validation_ledgers
    test_samples, test_ledgers = split_data["test"]
    final_encoder = PositionalWEncoder().fit(train_validation_ledgers)
    train_validation_x = final_encoder.transform(train_validation_ledgers)
    test_x = final_encoder.transform(test_ledgers)
    selected = best[1]
    weights = fit_logistic(
        train_validation_x,
        labels_array(train_validation_samples),
        l2=float(selected["l2"]),
        class_weight=bool(selected["class_weight_balanced"]),
        learning_rate=0.15,
        epochs=800,
    )
    predictions = prediction_dict(test_samples, predict_logistic(test_x, weights))
    report = {
        "schema_version": "privte_frozen_positional_w_sequence_baseline.v1",
        "protocol": (
            "Each W01-W12 position has distinct component features. Fit on train, "
            "select L2/class weighting on validation, refit train+validation, "
            "evaluate test once."
        ),
        "split_counts": counts,
        "selected_parameters": {
            "l2": selected["l2"],
            "class_weight_balanced": selected["class_weight_balanced"],
        },
        "validation_trials": trials,
        "final_encoded_feature_count": len(final_encoder.vocabulary) + MAX_WINDOWS,
        "test_metrics": evaluate_predictions(test_samples, predictions),
        "privacy_note": (
            "The model uses only ordered canonical W claims; it does not receive "
            "sample IDs, raw paths, raw media, or auxiliary private modalities."
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as file:
        for sample in test_samples:
            file.write(
                json.dumps(
                    {
                        "sample_id": sample.sample_id,
                        "target_label": sample.label,
                        "prediction": predictions[sample.sample_id],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "encoded_feature_count": len(final_encoder.vocabulary) + MAX_WINDOWS,
                "selected_l2": selected["l2"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
