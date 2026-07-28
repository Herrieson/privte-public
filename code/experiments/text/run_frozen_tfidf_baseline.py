#!/usr/bin/env python3
"""Run a frozen-split TF-IDF linear baseline over model-facing evidence."""

from __future__ import annotations

import argparse
import json
import math
import re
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


TOKEN_RE = re.compile(r"[a-z0-9_]+")
SKIP_FIELDS = {
    "sample_id",
    "source_person_uid",
    "requested_model_output",
    "task",
}
SPLITS = {"train", "validation", "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-features", type=int, default=12000)
    parser.add_argument("--minimum-document-frequency", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def public_text(value: Any) -> str:
    parts: list[str] = []

    def visit(item: Any, key: str | None = None) -> None:
        if key in SKIP_FIELDS:
            return
        if isinstance(item, dict):
            for child_key, child in sorted(item.items()):
                visit(child, str(child_key))
        elif isinstance(item, list):
            for child in item:
                visit(child, key)
        elif isinstance(item, str):
            parts.append(item.lower())
        elif isinstance(item, bool | int | float):
            parts.append(str(item).lower())

    visit(value)
    return " ".join(parts)


def text_from_record(record: dict[str, Any]) -> str:
    raw = record.get("text_evidence")
    if not isinstance(raw, str):
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw.lower()
    return public_text(parsed)


def token_counts(text: str) -> Counter[str]:
    tokens = TOKEN_RE.findall(text)
    counts = Counter(tokens)
    counts.update(
        f"{left}__{right}" for left, right in zip(tokens, tokens[1:], strict=False)
    )
    return counts


class TfidfEncoder:
    def __init__(self, *, maximum_features: int, minimum_document_frequency: int):
        self.maximum_features = maximum_features
        self.minimum_document_frequency = minimum_document_frequency
        self.vocabulary: dict[str, int] = {}
        self.idf = np.asarray([], dtype=float)

    def fit(self, texts: list[str]) -> "TfidfEncoder":
        document_frequency = Counter()
        collection_frequency = Counter()
        for text in texts:
            counts = token_counts(text)
            document_frequency.update(counts)
            collection_frequency.update(counts)
        candidates = [
            token
            for token, count in document_frequency.items()
            if count >= self.minimum_document_frequency
        ]
        candidates.sort(
            key=lambda token: (-document_frequency[token], -collection_frequency[token], token)
        )
        candidates = candidates[: self.maximum_features]
        self.vocabulary = {token: index for index, token in enumerate(candidates)}
        self.idf = np.asarray(
            [
                math.log((1 + len(texts)) / (1 + document_frequency[token])) + 1
                for token in candidates
            ],
            dtype=float,
        )
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), len(self.vocabulary)), dtype=float)
        for row, text in enumerate(texts):
            counts = token_counts(text)
            total = sum(counts.values()) or 1
            for token, count in counts.items():
                column = self.vocabulary.get(token)
                if column is not None:
                    matrix[row, column] = (count / total) * self.idf[column]
            norm = float(np.linalg.norm(matrix[row]))
            if norm:
                matrix[row] /= norm
        return matrix


def load_samples(path: Path) -> dict[str, tuple[list[Sample], list[str]]]:
    result = {split: ([], []) for split in SPLITS}
    for record in read_jsonl(path):
        split = str(record.get("split") or "")
        label = target_label(record)
        if split not in SPLITS or not label:
            continue
        sample = Sample(
            sample_id=str(record.get("sample_id") or ""),
            label=label,
            features={},
            risk_label_counts=(record.get("target_label") or {}).get(
                "risk_label_counts", {}
            ),
        )
        result[split][0].append(sample)
        result[split][1].append(text_from_record(record))
    return result


def labels_array(samples: list[Sample]) -> np.ndarray:
    labels = {label: index for index, label in enumerate(
        ["no_observed_risk", "mild_risk", "moderate_risk", "high_risk"]
    )}
    return np.asarray([labels[sample.label] for sample in samples], dtype=int)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_data = load_samples(args.evidence_jsonl)
    counts = {split: len(split_data[split][0]) for split in SPLITS}
    if any(not counts[split] for split in SPLITS):
        raise SystemExit(f"All frozen splits are required; counts={counts}")

    train_samples, train_texts = split_data["train"]
    validation_samples, validation_texts = split_data["validation"]
    encoder = TfidfEncoder(
        maximum_features=args.maximum_features,
        minimum_document_frequency=args.minimum_document_frequency,
    ).fit(train_texts)
    train_x = encoder.transform(train_texts)
    validation_x = encoder.transform(validation_texts)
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
                learning_rate=0.2,
                epochs=900,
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
    train_validation_texts = train_texts + validation_texts
    test_samples, test_texts = split_data["test"]
    final_encoder = TfidfEncoder(
        maximum_features=args.maximum_features,
        minimum_document_frequency=args.minimum_document_frequency,
    ).fit(train_validation_texts)
    final_x = final_encoder.transform(train_validation_texts)
    test_x = final_encoder.transform(test_texts)
    selected = best[1]
    weights = fit_logistic(
        final_x,
        labels_array(train_validation_samples),
        l2=float(selected["l2"]),
        class_weight=bool(selected["class_weight_balanced"]),
        learning_rate=0.2,
        epochs=900,
    )
    predictions = prediction_dict(test_samples, predict_logistic(test_x, weights))
    report = {
        "schema_version": "privte_frozen_tfidf_linear_baseline.v1",
        "protocol": (
            "Train vocabulary/model on train, select regularization on validation, "
            "refit vocabulary/model on train+validation, evaluate test once."
        ),
        "split_counts": counts,
        "selected_parameters": {
            "l2": selected["l2"],
            "class_weight_balanced": selected["class_weight_balanced"],
        },
        "validation_trials": trials,
        "final_vocabulary_size": len(final_encoder.vocabulary),
        "test_metrics": evaluate_predictions(test_samples, predictions),
        "privacy_note": (
            "The classifier receives model-facing evidence text with sample/linking "
            "identifiers removed before tokenization."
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
                "vocabulary_size": len(final_encoder.vocabulary),
                "selected_l2": selected["l2"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
