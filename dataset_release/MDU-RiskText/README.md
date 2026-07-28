# MDU-RiskText

MDU-RiskText contains all 850 participant-level textual evidence records for
the three headline evidence settings. Each setting is split into train,
validation, and test gzip-compressed JSONL files.

Every row has the following fields:

- `schema_version`: public participant-record schema version;
- `sample_id`: stable public participant ID shared across settings;
- `split`: `train`, `validation`, or `test`;
- `target_label`: ordinal risk label and aggregated window-label counts;
- `benchmark_setting`: evidence configuration name;
- `llm_evidence_package`: structured model-facing JSON object;
- `text_evidence`: compact serialization of that same package.

The public files preserve the complete model-facing inputs. They intentionally
exclude redundant internal feature blocks, source paths, source filenames,
internal participant IDs, and preprocessing debug views that were not supplied
to benchmark models.
