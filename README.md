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

This repository contains implementation code, a synthetic example, aggregate
cohort statistics, and aggregate benchmark results. It does not contain raw
video, images, audio, exact heart-rate sequences, application names, raw
questionnaire answers, source paths, participant identities, prompts, or
participant-level model generations.

The complete participant-level MDU-RiskText release is subject to a separate
governance decision because privacy-filtered text remains sensitive derived
data. The placeholder access page is:

```text
https://example.com/mdu-risktext
```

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

Do not upload the internal manifest, local provenance sidecars, raw media, or
participant-level generated evidence without the applicable release approval.

## Benchmark runners

Given an approved participant-level evidence JSONL with frozen splits:

```bash
# Trained structured baselines
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/tabular/run_frozen_split_baselines.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/tabular \
  --features extended

# TF-IDF text baseline
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/text/run_frozen_tfidf_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/tfidf

# Ordered-W baseline
PYTHONPATH=code:code/pipeline uv run python \
  code/experiments/sequence/run_frozen_w_sequence_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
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

The MIT license applies to the released software code. It does not grant
access to participant-level MDU-RiskText records or restricted source
modalities; those remain subject to separate governance and data-use terms.

## Before publishing to GitHub

Replace the `example.com` placeholders and `Anonymous Authors` when the
submission policy permits, then run:

```bash
bash tools/run_smoke_tests.sh
uv run python tools/make_checksums.py
sha256sum --check SHA256SUMS
```

The release audit rejects raw media, spreadsheets, model weights, credentials,
developer paths, unexpected file types, files larger than 10 MiB, and symbolic
links. `SHA256SUMS` covers every committed release file except itself.

## Citation

Citation metadata is provided in `CITATION.cff`. Replace `Anonymous Authors`
and the placeholder repository URL when the submission's anonymity policy
allows it. See [PUBLISHING.md](PUBLISHING.md) for the final upload checklist.
