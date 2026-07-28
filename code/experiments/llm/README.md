# Text-Only LLM Baseline

`run_llm_baseline.py` evaluates any OpenAI-compatible chat-completions model on
PriVTE/MDU-RiskText evidence. It sends only the serialized `text_evidence`
field to the endpoint. `target_label` is read only after inference for metrics.

`diagnosis_v2` is retained as the exact historical experiment-profile
identifier used for the reported runs. Its output is a research risk grade,
not a clinical diagnosis.

## Dry run on the synthetic example

From the release root:

```bash
uv run python code/experiments/llm/run_llm_baseline.py \
  --evidence-jsonl data/examples/synthetic_evidence.jsonl \
  --output-dir outputs/llm_dry_run \
  --prompt-profile diagnosis_v2 \
  --dry-run \
  --overwrite
```

## OpenAI-compatible endpoint

```bash
export LLM_BASE_URL=https://your-provider.example/v1
export LLM_API_KEY=replace_me
export LLM_MODEL=your-model-id

uv run python code/experiments/llm/run_llm_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/llm/your-model-id \
  --prompt-profile diagnosis_v2 \
  --workers 1 \
  --overwrite
```

The runner supports resume-safe JSONL writing, schema validation, format
retries, ordinal metrics, abstention, citation integrity, and bootstrap
confidence intervals. Do not upload generated prompts or participant-level
predictions unless the applicable release review explicitly permits them.
