# Dataset Card: MDU-RiskText / MDU-RiskBench

## Summary

MDU-RiskText is a privacy-filtered textual evidence resource derived from
sensitive videos collected during young participants' digital-device use.
MDU-RiskBench evaluates text-only ordinal risk screening using PriVTE video
evidence alone, privacy-filtered non-video context alone, or both.

The source cohort was field-collected in primary, middle, and high school
settings in Beijing, Zhejiang, Inner Mongolia, and other regions. This wording
describes the collected cohort and does not imply representativeness of any
region, school system, cultural group, or population.

## Data collection

Participants completed an approximately 45-minute tablet-use session under the
study protocol. The restricted collection synchronously includes front-camera
video, foreground-application records, wearable heart-rate measurements, and
questionnaire information. Modalities are aligned to one-minute windows. Human
annotators reviewed available multimodal evidence and provided window-level
judgments and modality confidence scores; participant-level targets are
aggregated from the window judgments.

The study protocol passed ethics review, and schools, guardians, and
participants provided consent or assent as required.

## Task and labels

The task is participant-level, text-only ordinal screening with these labels:

- `no_observed_risk`
- `mild_risk`
- `moderate_risk`
- `high_risk`
- `insufficient_evidence` as an abstention state, not a fifth severity level

The labels are field-derived screening judgments, not clinical diagnoses.

## PriVTE representation

PriVTE locally estimates narrow observable components, applies quality and
privacy gates, and emits an ordered `W` evidence ledger. Derived `T`
transitions and `E` episodes cite their supporting `W` identifiers. The
model-facing representation uses relative stages and categorical/coarsened
claims rather than source paths, frames, coordinates, exact timestamps, screen
content, or appearance descriptions.

## Composition

The final benchmark has:

| Statistic | Value |
|---|---:|
| Participants | 850 |
| Selected videos | 9,831 |
| Train / validation / test | 593 / 131 / 126 |
| No observed / mild / moderate / high | 226 / 432 / 172 / 20 |

## Privacy and release

The public repository distributes all 850 participant-level MDU-RiskText
records under `dataset_release/`, using stable public sample IDs shared across
the three benchmark configurations. The released representation contains the
complete model-facing evidence used in the experiments and omits redundant
internal preprocessing and debug views.

The release does not distribute source video, images, audio, OCR/ASR, exact
heart rate, app or package names, raw questionnaire responses, precise
timestamps, source paths, face embeddings, high-frequency landmarks, identity
mappings, or identity-bearing operational fields. Users must not attempt
re-identification or combine the evidence with outside identity sources.

## Intended uses

- research on privacy-preserving behavioral representations;
- text-only ordinal screening and selective prediction;
- evidence grounding, citation integrity, and human-review workflows;
- representation comparison against direct-video systems.

## Out-of-scope uses

- medical diagnosis;
- automated punishment, discipline, eligibility, or surveillance decisions;
- identifying individual participants or institutions;
- inferring protected, psychological, emotional, or clinical attributes not
  supplied by the evidence;
- claims of population representativeness or causal effect.

## Known considerations

Front-camera observability varies with occlusion, viewpoint, lighting,
multi-person scenes, camera motion, and participant position. The source risk
fields show subjective boundary variation, especially between nearby ordinal
levels, and the high-risk class is small. Users should report ordinal distance,
class-wise behavior, abstention, and uncertainty rather than accuracy alone.

## Citation and contact

Citation metadata is provided in the repository-level `CITATION.cff`. File
hashes and row counts are recorded in `dataset_release/MANIFEST.json`.
