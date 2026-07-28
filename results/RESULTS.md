# MDU-RiskBench Aggregate Results

This directory contains aggregate, participant-free results corresponding to
the frozen 850-participant benchmark. It does not contain prompts,
participant-level predictions, sample identifiers, source paths, or free-form
model generations.

## Trained video-only baselines

The supervised representation track fits models on 593 participants, selects
on 131, and evaluates once on the 126-participant held-out test split.

| Method | Accuracy | Macro-F1 | Ordinal MAE | QWK | Within one level | Elevated recall |
|---|---:|---:|---:|---:|---:|---:|
| Majority | .492 | .165 | .532 | .000 | .976 | .000 |
| TF-IDF | .619 | .331 | **.421** | .284 | **.968** | .000 |
| Logistic | .468 | **.400** | .746 | **.338** | .810 | **.630** |
| Boosted stumps | **.635** | .348 | **.421** | .288 | .960 | .000 |
| Positional-W | .508 | .383 | .635 | .300 | .873 | .407 |

Machine-readable versions are in
`tables/trained_video_only_baselines.{csv,json}`.

## Four-LLM evidence comparison

Each zero-shot model is evaluated on all 850 participants. The table reports
the mean across Qwen3.6-Flash, DeepSeek-V4-Flash, GPT-5.6-Terra, and
Gemini-3.5-Flash.

| Evidence setting | Accuracy | Macro-F1 | Ordinal MAE | QWK | Within one level | Severe error | Abstention |
|---|---:|---:|---:|---:|---:|---:|---:|
| Video only | .229 | .125 | .959 | .012 | .798 | .202 | .149 |
| Non-video only | .488 | .335 | .567 | .344 | .942 | .059 | .007 |
| All filtered text | **.513** | **.339** | **.524** | **.352** | **.960** | **.040** | **.006** |

Adding PriVTE evidence to the privacy-filtered non-video context reduces mean
ordinal MAE for every evaluated LLM. Complete per-model values are in
`tables/llm_full_matrix.{csv,json}` and the four-model means are in
`tables/llm_setting_means.{csv,json}`.

## Matched direct-video comparison

The direct-video comparison uses the same 704 participants for all systems.
Accuracy includes every participant. Ordinal metrics are selective for PriVTE
because its downstream LLM may abstain; both direct-video VLMs have full
coverage.

| Input and model | Accuracy | Macro-F1 | Coverage | Selective MAE | Selective within one |
|---|---:|---:|---:|---:|---:|
| Direct video + Keye-VL-1.5-8B | .175 | .074 | 1.000 | 1.102 | .750 |
| Direct video + Qwen3-VL-8B | .251 | .144 | 1.000 | .970 | .803 |
| PriVTE text + Qwen3.6-Flash | **.394** | **.209** | .962 | **.721** | **.883** |

The comparison is a system-level evaluation; downstream model architectures
and serving stacks are not held fixed. Machine-readable values are in
`tables/direct_video_comparison.{csv,json}`.

## Audits

- Device-context precision/agreement: 1.00/1.00.
- Hand-device interaction precision/agreement: .92/.98.
- Repeated-operation precision/agreement: .86/.93.
- Quality-limitation recall/agreement: .94/.95.
- All 25,640 citations in 3,400 combined-setting outputs resolve to supplied
  evidence identifiers.
- In a label-blind review of 400 rationales, 400/400 were semantically
  supported by cited evidence and 0/400 contained the audited forms of
  unsupported semantic or diagnostic overreach.

The audit results are also available in `audit_results.json`.

## Figures

- `figures/privte_framework.pdf`
- `figures/direct_video_comparison.pdf`
- `figures/llm_complementarity.pdf`

These are paper-facing aggregate figures and contain no participant-level
records.

