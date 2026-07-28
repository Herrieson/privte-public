# Frozen Text Baselines

`run_frozen_tfidf_baseline.py` implements the conventional TF-IDF plus
regularized linear classifier required by MDU-RiskBench. It builds the
vocabulary on train, selects regularization on validation, refits on
train+validation, and evaluates the immutable test split once.

The tokenizer removes `sample_id`, source participant IDs, and requested-output
schema boilerplate before creating word unigram/bigram features. It never reads
raw media, paths, app names, questionnaire answers, or exact heart-rate values.

```bash
uv run python code/experiments/text/run_frozen_tfidf_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/text/tfidf_linear
```
