from __future__ import annotations

import json
import unittest

from scripts.audit_llm_citation_integrity import audit


class CitationIntegrityAuditTests(unittest.TestCase):
    def test_citation_audit_separates_valid_and_invalid_ids(self) -> None:
        evidence = [
            {
                "sample_id": "s1",
                "text_evidence": json.dumps(
                    {"ordered_evidence_ledger": [{"evidence_id": "W01"}]}
                ),
            }
        ]
        predictions = [
            {
                "sample_id": "s1",
                "prediction": {"evidence_used": ["W01", "W99"]},
            }
        ]
        report = audit(evidence, predictions)
        self.assertEqual(report["total_citations"], 2)
        self.assertEqual(report["valid_citations"], 1)
        self.assertEqual(report["citation_id_validity_rate"], 0.5)
        self.assertEqual(report["all_citations_valid_record_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
