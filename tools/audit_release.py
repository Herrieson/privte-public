#!/usr/bin/env python3
"""Fail closed when a proposed PriVTE GitHub release contains risky files."""

from __future__ import annotations

import json
import gzip
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 10 * 1024 * 1024
IGNORED_TOP_LEVEL = {".git", ".venv", "outputs"}
IGNORED_ROOT_FILES = {"uv.lock"}

BLOCKED_SUFFIXES = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".wav",
    ".mp3",
    ".xlsx",
    ".xls",
    ".task",
    ".pt",
}

ALLOWED_BINARY_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}
BINARY_PATH_PATTERNS = {
    "developer_home": re.compile(rb"/home/(?!user\b)[A-Za-z0-9._-]+/"),
    "mounted_drive": re.compile(rb"/mnt/[a-zA-Z]/"),
    "windows_user": re.compile(rb"[A-Za-z]:\\Users\\[^\\]+\\"),
}
TEXT_SUFFIXES = {
    "",
    ".cff",
    ".csv",
    ".example",
    ".gitignore",
    ".json",
    ".jsonl",
    ".lock",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

COMPRESSED_JSONL_SUFFIX = ".jsonl.gz"

SECRET_PATTERNS = {
    "openai_style_secret": re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.I),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}

PATH_PATTERNS = {
    "developer_home": re.compile(r"/home/(?!user\b)[A-Za-z0-9._-]+/"),
    "mounted_drive": re.compile(r"/mnt/[a-zA-Z]/"),
    "windows_user": re.compile(r"[A-Za-z]:\\Users\\[^\\]+\\"),
}

SENSITIVE_NAME_PATTERNS = {
    "raw_modality_name": re.compile(
        r"(?:heartRate|questionnaire_list|usage\.json|label\.xlsx)", re.I
    ),
    "source_video_identifier": re.compile(r"\b\d{6}_VID_\d{4}_\d{2}_\d{2}_"),
}


def iter_files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.relative_to(ROOT).parts[0] not in IGNORED_TOP_LEVEL
        and path.relative_to(ROOT).as_posix() not in IGNORED_ROOT_FILES
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
    )


def main() -> int:
    violations: list[str] = []
    symlinks = sorted(
        path.relative_to(ROOT)
        for path in ROOT.rglob("*")
        if path.is_symlink()
        and path.relative_to(ROOT).parts[0] not in IGNORED_TOP_LEVEL
    )
    violations.extend(f"symbolic link is not allowed: {path}" for path in symlinks)
    files = iter_files()
    for path in files:
        rel = path.relative_to(ROOT)
        suffix = path.suffix.lower()
        if suffix in BLOCKED_SUFFIXES:
            violations.append(f"blocked file type: {rel}")
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            violations.append(
                f"file exceeds {MAX_FILE_BYTES} bytes: {rel} ({path.stat().st_size})"
            )
        if path.name.endswith(COMPRESSED_JSONL_SUFFIX):
            try:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    text = handle.read()
            except (OSError, UnicodeDecodeError) as exc:
                violations.append(f"invalid compressed JSONL {rel}: {exc}")
                continue
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    violations.append(
                        f"invalid JSON in {rel}:{line_number}: {exc.msg}"
                    )
                    break
            for name, pattern in SECRET_PATTERNS.items():
                if match := pattern.search(text):
                    violations.append(f"{name} in {rel}: {match.group(0)[:40]}")
            for name, pattern in PATH_PATTERNS.items():
                if match := pattern.search(text):
                    violations.append(f"{name} in {rel}: {match.group(0)}")
            for name, pattern in SENSITIVE_NAME_PATTERNS.items():
                if match := pattern.search(text):
                    violations.append(f"{name} in {rel}: {match.group(0)}")
            if match := re.search(r"evidence_internal_[A-Za-z0-9_-]+", text):
                violations.append(f"internal evidence ID in {rel}: {match.group(0)}")
            if match := re.search(r"\binternal_[A-Za-z0-9_-]+\b", text):
                violations.append(f"internal participant ID in {rel}: {match.group(0)}")
            continue
        if suffix in ALLOWED_BINARY_SUFFIXES:
            content = path.read_bytes()
            for name, pattern in BINARY_PATH_PATTERNS.items():
                if match := pattern.search(content):
                    rendered = match.group(0).decode("utf-8", errors="replace")
                    violations.append(f"{name} in binary {rel}: {rendered}")
            continue
        if suffix not in TEXT_SUFFIXES:
            violations.append(f"unreviewed file type: {rel}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append(f"non-text content in text-allowlisted file: {rel}")
            continue
        # Placeholder credentials and URLs are expected in .env.example and docs.
        if rel.name != ".env.example":
            for name, pattern in SECRET_PATTERNS.items():
                if match := pattern.search(text):
                    violations.append(f"{name} in {rel}: {match.group(0)[:40]}")
        for name, pattern in PATH_PATTERNS.items():
            if match := pattern.search(text):
                violations.append(f"{name} in {rel}: {match.group(0)}")
        if rel.parts[:2] == ("data", "examples"):
            for name, pattern in SENSITIVE_NAME_PATTERNS.items():
                if match := pattern.search(text):
                    violations.append(f"{name} in {rel}: {match.group(0)}")

    sample = ROOT / "data/examples/synthetic_evidence.jsonl"
    privacy_audit = ROOT / "code/scripts/audit_privacy_evidence.py"
    if sample.exists() and privacy_audit.exists():
        command = [
            sys.executable,
            str(privacy_audit),
            str(sample),
            "--strict-release",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode:
            violations.append("strict evidence privacy audit failed")

    dataset_verifier = ROOT / "dataset_release/scripts/verify_release.py"
    if dataset_verifier.exists():
        completed = subprocess.run(
            [sys.executable, str(dataset_verifier)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode:
            violations.append(
                "dataset release verification failed: "
                + completed.stderr.strip()[:500]
            )

    report = {
        "schema_version": "privte_github_release_audit.v1",
        "release_root": ".",
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "maximum_allowed_file_bytes": MAX_FILE_BYTES,
        "violation_count": len(violations),
        "violations": violations,
    }
    print(json.dumps(report, indent=2))
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
