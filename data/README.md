# MDU-RiskText and MDU-RiskBench Data

This directory documents the data interface used by PriVTE and
MDU-RiskBench. It intentionally does **not** contain source videos, audio,
images, exact heart-rate sequences, raw application logs, questionnaire
answers, operational paths, or participant identities.

## Included now

- `cohort_summary.json`: aggregate statistics for the frozen 850-participant
  benchmark;
- `schema/mdu_risktext_record.schema.json`: participant-level record contract;
- `examples/synthetic_evidence.jsonl`: one fully synthetic example for code
  testing and prompt inspection.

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

## Release tiers

The project distinguishes three data tiers:

| Tier | Intended contents | Access |
|---|---|---|
| Internal raw | Source video/audio, exact logs, questionnaires, operational metadata | Not released |
| Controlled research | Approved PriVTE text and coarse auxiliary summaries | Data-use review required |
| Public lite | Schema, synthetic examples, aggregate statistics, approved coarsened evidence | Public when approved |

Textual evidence is sensitive derived data. Removing raw video does not make a
record anonymous by default, because a rare combination of temporal behavior
and contextual attributes may remain linkable.

## Access placeholder

The participant-level controlled release will be linked here after governance
review:

```text
https://example.com/mdu-risktext
```

The access process should describe the requesting institution, research
purpose, storage controls, retention period, non-reidentification commitment,
and prohibition on punitive or disciplinary use.

