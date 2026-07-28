#!/usr/bin/env python3
"""Write SHA-256 checksums for the public release, excluding the checksum file."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "SHA256SUMS"
IGNORED_TOP_LEVEL = {".git", ".venv", "outputs"}
IGNORED_ROOT_FILES = {"uv.lock"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    paths = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path != OUT
        and path.relative_to(ROOT).parts[0] not in IGNORED_TOP_LEVEL
        and path.relative_to(ROOT).as_posix() not in IGNORED_ROOT_FILES
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
    )
    OUT.write_text(
        "".join(f"{digest(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in paths),
        encoding="utf-8",
    )
    print(f"Wrote {len(paths)} checksums to {OUT}")


if __name__ == "__main__":
    main()
