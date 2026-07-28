# Frozen Ordered-W Baseline

`run_frozen_w_sequence_baseline.py` is an explicitly order-aware non-LLM
baseline. It encodes the component claims at each canonical `W01`--`W12`
position separately and trains an L2 multinomial classifier. Shuffling `W`
records therefore changes the model input.

The vocabulary/encoder is fitted on train, regularization and class weighting
are selected on validation, the model is refit on train+validation, and test is
evaluated once.

```bash
uv run python code/experiments/sequence/run_frozen_w_sequence_baseline.py \
  --evidence-jsonl /path/to/controlled/mdu_risktext.jsonl \
  --output-dir outputs/sequence/positional_w
```
