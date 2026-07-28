# MDU-RiskText and MDU-RiskBench Data

This directory contains supporting schemas, aggregate cohort metadata, and a
synthetic example. The complete public MDU-RiskText and MDU-RiskBench release
is stored in [`../dataset_release/`](../dataset_release/README.md).

## Included now

- `cohort_summary.json`: aggregate statistics for the frozen 850-participant
  benchmark;
- `schema/mdu_risktext_record.schema.json`: participant-level record contract;
- `examples/synthetic_evidence.jsonl`: one fully synthetic example for code
  testing and prompt inspection.
- `../dataset_release/MDU-RiskText/`: all 850 participant-level records in
  three aligned evidence configurations;
- `../dataset_release/MDU-RiskBench/`: participant index, benchmark contract,
  prediction schema, reference results, and evaluation protocol.

The synthetic row is not a study participant and must not be used as an
empirical result.

## Frozen cohort

MDU-RiskBench contains 850 participants and 9,831 selected source videos. The
participant-disjoint split is 593/131/126 for train/validation/test. The four
ordinal target groups contain 226 no-observed-risk, 432 mild-risk, 172
moderate-risk, and 20 high-risk participants.

Each participant contributes at most 12 videos selected uniformly over source
order. Every selected file must be nonempty, parseable, contain a video stream
with known duration, and provide at least four seconds of video. A selected-file
failure excludes the participant; the protocol does not replace the failed
selection with a neighboring video.

## Public configurations

The release contains `video_only`, `non_video_only`, and
`all_filtered_text`. Each configuration has the same 850 public sample IDs,
frozen labels, and participant-disjoint splits. Run:

```bash
uv run python dataset_release/scripts/verify_release.py
```

from the repository root to verify all files and cross-configuration
alignment. The source media and operational identity mappings are not part of
these textual benchmark records.
