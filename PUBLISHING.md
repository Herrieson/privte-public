# GitHub Publishing Checklist

The `github_release` directory is designed to become a standalone public
repository. Run the following commands from inside this directory.

## 1. Replace public placeholders

Update these values after the venue's anonymity policy permits disclosure:

- `Anonymous Authors` in `CITATION.cff`;
- `https://example.com/privte-code` in `CITATION.cff`;
- `https://example.com/mdu-risktext` in the repository and dataset READMEs;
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

Confirm that the commit contains no raw or participant-level data, local
manifests, prompts, generations, credentials, model weights, symlinks, or
spreadsheet exports.

## 4. Create the standalone repository

Only do this after copying `github_release` outside the private working tree,
or after confirming that a nested Git repository is desired:

```bash
git init -b main
git add .
git diff --cached --check
git commit -m "Initial PriVTE public research release"
git remote add origin https://github.com/ORG/REPOSITORY.git
git push -u origin main
```

Before removing submission anonymity, check the venue policy and the GitHub
organization, user profile, commit author, repository URL, issues, and release
metadata for identity disclosure.
