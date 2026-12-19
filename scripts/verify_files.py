"""Verify the published artifact inventory relative to this Git checkout."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "checksums.sha256"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write", action="store_true", help="maintainer mode to refresh the manifest"
    )
    args = parser.parse_args()
    if args.write:
        files = [
            p
            for area in ("data", "results", "paper")
            for p in (ROOT / area).rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix not in {".aux", ".out", ".log"}
        ]
        paths = sorted(str(p.relative_to(ROOT)) for p in files)
        if not {"paper/source.tar.gz", "paper/main.pdf", "results/verdict.json"} <= set(paths):
            raise ValueError("build the paper and benchmark first")
        INDEX.write_text(
            "".join(
                hashlib.sha256((ROOT / p).read_bytes()).hexdigest() + "  " + p + "\n" for p in paths
            )
        )
    lines = INDEX.read_text().splitlines()
    for row in lines:
        expected, rel = row.split("  ", 1)
        path = ROOT / rel
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError("unexpected nonlocal target")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("mismatch in " + rel)
    print(f"Verified {len(lines)} artifact digests")


if __name__ == "__main__":
    main()
