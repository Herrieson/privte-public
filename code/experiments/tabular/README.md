# Tabular Baselines

This directory contains non-LLM baselines for MDU-RiskBench.

The tabular runner uses only privacy-filtered structured fields from PriVTE V3
evidence. It does not read raw videos, frames, raw paths, prompt text, exact
timestamps, app names, heart-rate values, questionnaire answers, or labels as
input features.

Use:

```bash
uv run python code/experiments/tabular/run_tabular_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/tabular/extended \
  --features extended \
  --overwrite
```

For the compact field set discussed during V3 analysis, plus coarse coverage
fields needed to detect insufficient evidence:

```bash
uv run python code/experiments/tabular/run_tabular_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/tabular/core \
  --features core \
  --overwrite
```

For the video-external structured baseline over privacy-filtered app,
heart-rate, and questionnaire summaries:

```bash
uv run python code/experiments/tabular/run_tabular_baseline.py \
  --evidence-jsonl /path/to/controlled/non_video_only.jsonl \
  --output-dir outputs/tabular/non_video_only \
  --features auxiliary \
  --overwrite
```

Outputs:

```text
metrics.json       # aggregate metrics for majority, rule, naive_bayes, knn1, knn3
predictions.csv    # per-sample predictions and explanation details
predictions.jsonl  # same predictions in JSONL
features.csv       # extracted structured features
```

Interpretation:

- `majority` is the label-prior baseline.
- `rule` is a fixed transparent heuristic over structured evidence fields.
- `naive_bayes`, `knn1`, and `knn3` are dependency-free leave-one-out tabular
  learners.
- `ordinal_centroid` predicts a continuous ordered score from label prototypes.
- `cumulative_ordinal` predicts the three ordered boundaries and enforces
  monotonic cumulative probabilities.
- `two_stage_ordinal` first applies an evidence-sufficiency gate and then runs
  cumulative ordinal prediction; `insufficient_evidence` is therefore an
  abstention rather than a fifth severity class.
- `auxiliary` feature mode uses only video-external privacy-filtered summaries:
  coarse app categories, heart-rate statistical bins, and questionnaire
  risk-signal bins.

This is intended as a simple signal-presence baseline, not a tuned classifier. If these
baselines cannot beat the majority class on a larger labeled set, the structured
evidence may not contain enough label-aligned signal for the current task.

Do not tune the sufficiency gate or ordinal thresholds on the held-out test
split. Replace leave-one-out with frozen participant-disjoint train/validation/
test evaluation when the final cohort is available.

For paper-facing trained baselines on evidence that already contains frozen
participant splits, use:

```bash
uv run python code/experiments/tabular/run_frozen_split_baselines.py \
  --evidence-jsonl <frozen-evidence.jsonl> \
  --output-dir outputs/tabular/frozen_extended \
  --features extended
```

This runner fits on train, selects hyperparameters on validation, refits on
train+validation, and evaluates test once. It includes a label-prior majority
baseline, L2-regularized multinomial logistic regression, and multiclass
gradient-boosted decision stumps. The implementations use NumPy and do not
require scikit-learn or XGBoost.
