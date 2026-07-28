from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.llm import run_llm_baseline  # noqa: E402


def write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


class RunLlmBaselineTest(unittest.TestCase):
    def run_dry_run(
        self,
        evidence_path: Path,
        output_dir: Path,
        *extra_args: str,
    ) -> int:
        argv = [
            "run_llm_baseline.py",
            "--evidence-jsonl",
            str(evidence_path),
            "--output-dir",
            str(output_dir),
            "--dry-run",
            *extra_args,
        ]
        with patch.object(sys, "argv", argv):
            return run_llm_baseline.main()

    def test_split_filter_is_applied_before_limit_and_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_path = root / "evidence.jsonl"
            output_dir = root / "output"
            write_jsonl(
                evidence_path,
                [
                    {"sample_id": "train-1", "split": "train", "text_evidence": "{}"},
                    {"sample_id": "test-1", "split": "test", "text_evidence": "{}"},
                    {"sample_id": "test-2", "split": "test", "text_evidence": "{}"},
                    {
                        "sample_id": "validation-1",
                        "split": "validation",
                        "text_evidence": "{}",
                    },
                ],
            )

            result = self.run_dry_run(
                evidence_path,
                output_dir,
                "--split",
                "test",
                "--limit",
                "1",
            )

            self.assertEqual(result, 0)
            prompts = read_jsonl(output_dir / "prompts.jsonl")
            self.assertEqual([item["sample_id"] for item in prompts], ["test-1"])
            config = json.loads((output_dir / "run_config.json").read_text())
            self.assertEqual(config["requested_split"], "test")
            self.assertEqual(config["selected_record_count"], 1)
            self.assertEqual(config["selected_split_counts"], {"test": 1})

    def test_default_all_and_resume_rewrite_prompts_without_removing_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_path = root / "evidence.jsonl"
            output_dir = root / "output"
            records = [
                {"sample_id": "train-1", "split": "train", "text_evidence": "{}"},
                {"sample_id": "test-1", "split": "test", "text_evidence": "{}"},
            ]
            write_jsonl(evidence_path, records)

            self.assertEqual(self.run_dry_run(evidence_path, output_dir), 0)
            predictions_path = output_dir / "predictions.jsonl"
            prediction_text = '{"sample_id":"train-1","prediction":null}\n'
            predictions_path.write_text(prediction_text, encoding="utf-8")
            with (output_dir / "prompts.jsonl").open("a", encoding="utf-8") as file:
                file.write('{"sample_id":"stale"}\n')

            self.assertEqual(self.run_dry_run(evidence_path, output_dir), 0)

            prompts = read_jsonl(output_dir / "prompts.jsonl")
            self.assertEqual(
                [item["sample_id"] for item in prompts],
                ["train-1", "test-1"],
            )
            self.assertEqual(predictions_path.read_text(), prediction_text)
            config = json.loads((output_dir / "run_config.json").read_text())
            self.assertEqual(config["requested_split"], "all")
            self.assertEqual(config["selected_record_count"], 2)
            self.assertEqual(config["selected_split_counts"], {"test": 1, "train": 1})

    def test_overwrite_still_removes_existing_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_path = root / "evidence.jsonl"
            output_dir = root / "output"
            write_jsonl(
                evidence_path,
                [
                    {
                        "sample_id": "test-1",
                        "split": "test",
                        "text_evidence": "{}",
                    }
                ],
            )
            output_dir.mkdir()
            predictions_path = output_dir / "predictions.jsonl"
            predictions_path.write_text(
                '{"sample_id":"test-1","prediction":null}\n',
                encoding="utf-8",
            )

            self.assertEqual(
                self.run_dry_run(evidence_path, output_dir, "--overwrite"),
                0,
            )

            self.assertFalse(predictions_path.exists())

    def test_diagnosis_v2_is_independent_and_removes_legacy_instructions(self) -> None:
        text_evidence = json.dumps(
            {
                "task": {"instruction": "先判断充分性并保持保守"},
                "observation_scope": {
                    "coverage": "balanced",
                    "raw_video_included": False,
                },
                "ordered_evidence_ledger": [
                    {
                        "evidence_id": "W01",
                        "evidence_role": "weak_context",
                        "claims": [{"name": "posture", "value": "close"}],
                        "limitations": [],
                    }
                ],
                "evidence_balance": {
                    "interpretation_policy": ["weak context must not dominate"]
                },
                "requested_model_output": {"risk_level": ["mild_risk"]},
            },
            ensure_ascii=False,
        )
        messages = run_llm_baseline.build_messages(
            {"text_evidence": text_evidence},
            prompt_profile="diagnosis_v2",
        )

        system = messages[0]["content"]
        user = messages[-1]["content"]
        self.assertIn("研究级青少年电子产品沉迷风险分级专家", system)
        self.assertIn("作出你自己的独立判断", system)
        self.assertIn("这是研究数据上的风险分级", system)
        self.assertNotIn("人工聚合", system)
        self.assertNotIn("模仿", system)
        self.assertNotIn('"task"', user)
        self.assertNotIn('"evidence_role"', user)
        self.assertNotIn('"evidence_balance"', user)
        self.assertNotIn('"requested_model_output"', user)
        self.assertIn('"risk_level"', user)
        self.assertIn('"rationale"', user)
        self.assertNotIn('"counterevidence_used"', user)
        self.assertNotIn('"needs_human_review"', user)

    def test_parse_json_response_tolerates_provider_trailing_junk(self) -> None:
        response = (
            '{"risk_level":"mild_risk","confidence":"medium",'
            '"evidence_used":["A03"],"rationale":"test"}\n}"'
        )

        parsed, error = run_llm_baseline.parse_json_response(response)

        self.assertIsNone(error)
        self.assertEqual(parsed["risk_level"], "mild_risk")

    def test_parse_json_response_repairs_standalone_quote_before_final_brace(self) -> None:
        response = (
            "{\n"
            '  "risk_level": "moderate_risk",\n'
            '  "confidence": "medium",\n'
            '  "evidence_used": ["A03"],\n'
            '  "rationale": "test"\n'
            '"\n'
            "}"
        )

        parsed, error = run_llm_baseline.parse_json_response(response)

        self.assertIsNone(error)
        self.assertEqual(parsed["risk_level"], "moderate_risk")

    def test_latest_predictions_by_sample_replaces_failed_attempt(self) -> None:
        items = [
            {"sample_id": "a", "prediction": None, "error": "old"},
            {"sample_id": "b", "prediction": {"risk_level": "mild_risk"}},
            {
                "sample_id": "a",
                "prediction": {"risk_level": "moderate_risk"},
                "error": None,
            },
        ]

        compacted = run_llm_baseline.latest_predictions_by_sample(items)

        self.assertEqual([item["sample_id"] for item in compacted], ["a", "b"])
        self.assertIsNone(compacted[0]["error"])
        self.assertEqual(compacted[0]["prediction"]["risk_level"], "moderate_risk")

    def test_refresh_existing_predictions_recovers_saved_raw_response(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "sample_id": "test-1",
                        "prediction": None,
                        "raw_response": (
                            '{"risk_level":"mild_risk","confidence":"medium",'
                            '"evidence_used":["A03"],"rationale":"test"}\n}"'
                        ),
                        "error": "json_decode_error",
                        "response_metadata": {"finish_reason": "stop"},
                    }
                ],
            )
            records = [
                {
                    "sample_id": "test-1",
                    "text_evidence": json.dumps(
                        {
                            "auxiliary_evidence_ledger": [
                                {"evidence_id": "A03", "claims": []}
                            ]
                        }
                    ),
                }
            ]

            seen = run_llm_baseline.refresh_existing_predictions(
                path,
                records=records,
                prompt_profile="diagnosis_v2",
            )

            self.assertEqual(seen, {"test-1"})
            recovered = read_jsonl(path)[0]
            self.assertIsNone(recovered["error"])
            self.assertTrue(recovered["recovered_from_saved_raw_response"])


if __name__ == "__main__":
    unittest.main()
