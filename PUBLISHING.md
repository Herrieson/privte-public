# GitHub Publishing Checklist

This repository contains the public code, results, MDU-RiskText, and
MDU-RiskBench release. Run the following commands from the repository root.

## 1. Replace public placeholders

Update these values after the venue's anonymity policy permits disclosure:

- `Anonymous Authors` in `CITATION.cff`;
- `https://example.com/privte-code` in `CITATION.cff`;
- the example endpoint URLs in `.env.example`, if stable public provider
  documentation should be linked.

Do not replace example API keys with real credentials.

## 2. Reproduce the public checks

```bash
uv sync --dev
bash tools/run_smoke_tests.sh
uv run python tools/make_checksums.py
sha256sum --check SHA256SUMS
```

The publication audit must report `violation_count: 0`.

## 3. Inspect the exact commit payload

```bash
git status --short
git ls-files
git count-objects -vH
```

Confirm that `dataset_release/` contains the intended 850-participant textual
release and that no raw media, internal identity mapping, local manifest,
participant-level model generation, credential, model weight, symlink, or
spreadsheet export is present.

## 4. Create the standalone repository

```bash
git add .
git diff --cached --check
git commit -m "Release MDU-RiskText and MDU-RiskBench"
git push -u origin main
```

Before removing submission anonymity, check the venue policy and the GitHub
organization, user profile, commit author, repository URL, issues, and release
metadata for identity disclosure.
