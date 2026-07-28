# PriVTE, MDU-RiskText, and MDU-RiskBench

This is the GitHub-ready research release for:

> **PriVTE: Privacy-Preserving Video-to-Text Evidence Encoding for Youth Digital Use Risk Screening**

PriVTE converts sensitive device-use video into structured, quality-aware
textual evidence. MDU-RiskText is the resulting field-derived evidence
resource, and MDU-RiskBench evaluates text-only ordinal risk screening across
trained models, LLMs, and direct-video VLM baselines.

The central pipeline is:

```text
sensitive video
  -> local visual components and scene-quality gates
  -> privacy filtering and coarse behavior claims
  -> ordered W ledger, T transitions, and E episodes
  -> text-only model and evidence-grounded output
```

## Repository layout

```text
code/
  pipeline/       PriVTE V3.2 evidence generation
  experiments/    trained, text, sequence, and LLM baselines
  scripts/        privacy, citation, ablation, quality, and error audits
  configs/        public algorithm configuration
  tests/          synthetic unit and smoke tests
data/
  examples/       fully synthetic evidence record
  schema/         participant-level record schema
  DATASET_CARD.md dataset construction, privacy, and intended use
dataset_release/
  MDU-RiskText/   complete 850-participant evidence release
  MDU-RiskBench/  frozen benchmark definition, index, and reference results
  scripts/        release verification and reference evaluation
results/
  tables/         participant-free CSV/JSON result tables
  figures/        aggregate paper figures
  RESULTS.md      concise result summary
tools/
  audit_release.py        fail-closed publication audit
  make_checksums.py       generate SHA-256 manifest
  run_smoke_tests.sh      run synthetic tests and release audits
PUBLISHING.md             final placeholder, audit, and Git commands
```

## What is and is not released

This repository contains the complete public 850-participant MDU-RiskText
release, the paired MDU-RiskBench definition, implementation code, schemas,
aggregate results, and verification tools. The public records use stable
`MDURT_######` identifiers and contain the complete model-facing textual
evidence used in the benchmark.

The dataset is under [`dataset_release/`](dataset_release/README.md). It
provides three aligned configurations---`video_only`, `non_video_only`, and
`all_filtered_text`---each split into 593 train, 131 validation, and 126 test
participants. It does not include source video, images, audio, participant
identity mappings, exact heart-rate sequences, raw application logs, raw
questionnaire answers, operational paths, or source filenames.

## Installation

Python 3.12 and `uv` are recommended:

```bash
uv sync --dev
```

The default environment covers the synthetic tests, privacy audits, trained
baselines, and LLM runner. Evidence generation from approved local videos also
requires the optional vision stack:

```bash
uv sync --dev --extra vision
```

PriVTE uses external MediaPipe and YOLO weights. Place the approved assets at:

```text
code/models/mediapipe/hand_landmarker.task
code/models/mediapipe/face_landmarker.task
code/models/yolo/yolo11n.pt
```

Model weights are intentionally excluded from Git. See
`code/models/README.md` and verify each upstream license before redistribution.

## Synthetic smoke test

The included example is fully synthetic and exists only to verify the evidence
schema and model interface:

```bash
PYTHONPATH=code:code/pipeline uv run python \
  code/scripts/audit_privacy_evidence.py \
  data/examples/synthetic_evidence.jsonl \
  --strict-release
```

Inspect the LLM prompt without making an API call:

```bash
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/llm/run_llm_baseline.py \
  --evidence-jsonl data/examples/synthetic_evidence.jsonl \
  --output-dir outputs/llm_dry_run \
  --prompt-profile diagnosis_v2 \
  --dry-run \
  --overwrite
```

Run the bundled smoke suite:

```bash
bash tools/run_smoke_tests.sh
```

## Released dataset

Verify the complete dataset bundle and all recorded SHA-256 hashes:

```bash
uv run python dataset_release/scripts/verify_release.py
```

Materialize one configuration as a conventional JSONL for the bundled
experiment runners:

```bash
mkdir -p outputs/released_data
gzip -cd \
  dataset_release/MDU-RiskText/video_only/train.jsonl.gz \
  dataset_release/MDU-RiskText/video_only/validation.jsonl.gz \
  dataset_release/MDU-RiskText/video_only/test.jsonl.gz \
  > outputs/released_data/video_only.jsonl
```

Each released row includes the public sample ID, frozen split, target label,
structured `llm_evidence_package`, and the equivalent compact
`text_evidence` string supplied to text-only models. See
[`dataset_release/MDU-RiskText/README.md`](dataset_release/MDU-RiskText/README.md)
for the record contract and
[`dataset_release/MDU-RiskBench/README.md`](dataset_release/MDU-RiskBench/README.md)
for prediction evaluation.

## Evidence generation on approved local data

The pipeline expects an internal participant manifest whose video paths remain
inside the approved environment:

```bash
PYTHONPATH=code:code/pipeline uv run python code/pipeline/build_evidence.py \
  --person-manifest /path/to/restricted/person_manifest.jsonl \
  --output-dir outputs/privte_v32 \
  --subset-name approved_run \
  --extractor privte_preprocessor_v32 \
  --extractor-config code/configs/algorithms/privte_preprocessor.v32.public.json \
  --resume \
  --continue-on-error
```

Internal manifests, local provenance sidecars, and raw source modalities are
not inputs to the public benchmark. Use the frozen records under
`dataset_release/` for released-data experiments.

## Benchmark runners

Given a materialized released evidence JSONL with frozen splits:

```bash
# Trained structured baselines
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/tabular/run_frozen_split_baselines.py \
  --evidence-jsonl outputs/released_data/video_only.jsonl \
  --output-dir outputs/tabular \
  --features extended

# TF-IDF text baseline
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/text/run_frozen_tfidf_baseline.py \
  --evidence-jsonl outputs/released_data/video_only.jsonl \
  --output-dir outputs/tfidf

# Ordered-W baseline
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/sequence/run_frozen_w_sequence_baseline.py \
  --evidence-jsonl outputs/released_data/video_only.jsonl \
  --output-dir outputs/positional_w
```

For LLM evaluation, copy `.env.example`, set the endpoint/model credentials in
your shell, and follow `code/experiments/llm/README.md`. Never commit real API
keys.

## Headline results

- Frozen video-only trained baseline: `.635` accuracy and `.421` ordinal MAE
  on the 126-participant test split.
- Four-LLM mean: adding PriVTE to privacy-filtered non-video text reduces MAE
  from `.567` to `.524` on all 850 participants.
- Matched 704-participant comparison: PriVTE with Qwen3.6-Flash obtains `.394`
  accuracy and `.721` selective MAE, compared with `.251`/`.970` for
  direct-video Qwen3-VL-8B.
- Component review precision is `1.00`, `.92`, and `.86` for device context,
  hand-device interaction, and repeated operation; quality-limitation recall
  is `.94`.
- All 25,640 combined-setting citation IDs resolve, and 400/400 sampled
  rationales are semantically supported by their cited evidence.

See [results/RESULTS.md](results/RESULTS.md) for the full aggregate tables and
metric definitions.

## Responsible use

The task is field-derived ordinal risk screening, not medical diagnosis.
Outputs should support research and human review, not automated punishment,
discipline, surveillance, or negative profiling. Do not infer identity,
emotion, mental state, impairment, or clinical status beyond the supplied
observable evidence.

The MIT license applies to the released software code. The public dataset is
distributed under the terms in
[`dataset_release/LICENSE_DATA.md`](dataset_release/LICENSE_DATA.md).

## Before publishing to GitHub

Replace `Anonymous Authors` when the submission policy permits, then run:

```bash
bash tools/run_smoke_tests.sh
uv run python tools/make_checksums.py
sha256sum --check SHA256SUMS
```

The release audit rejects raw media, spreadsheets, model weights, credentials,
developer paths, unexpected file types, files larger than 10 MiB, and symbolic
links. It also decompresses and scans the released JSONL shards.
`SHA256SUMS` covers every committed release file except itself.

## Citation

Citation metadata is provided in `CITATION.cff`. Replace `Anonymous Authors`
and the placeholder repository URL when the submission's anonymity policy
allows it. See [PUBLISHING.md](PUBLISHING.md) for the final upload checklist.
