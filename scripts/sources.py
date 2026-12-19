"""Pin public study inputs without modifying existing working copies or downloading on import."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def source(name, url, rev, folder, check):
    path = ROOT / "work" / name
    if not path.exists():
        if check:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Do not mutate a pre-existing checkout. Check the expected revision below.
        path.mkdir()
        git(path, "init", "--quiet")
        git(path, "remote", "add", "origin", url + ".git")
        if folder:
            git(path, "sparse-checkout", "init", "--cone")
            git(path, "sparse-checkout", "set", folder)
        git(path, "fetch", "--filter=blob:none", "--depth=1", "origin", rev)
        git(path, "checkout", "--detach", "--quiet", rev)
    got = git(path, "rev-parse", "HEAD")
    if got != rev:
        raise ValueError(f"{name} is at {got}. Expected {rev}. Existing checkout left in place.")
    sub = folder or "results.tar.gz"
    if git(path, "diff", "--name-only", "HEAD", "--", sub):
        raise ValueError(f"{name} has modified inputs")
    if not (path / sub).exists():
        raise FileNotFoundError(path / sub)
    print(name, got)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--check", action="store_true", help="offline verification of existing checkouts"
    )
    args = p.parse_args()
    spec = json.loads((ROOT / "study/protocol.json").read_text())
    extra = json.loads((ROOT / "study/confirmation.json").read_text())
    archive = spec["replay"]
    data = source("dqn_zoo", archive["repository"], archive["commit"], None, args.check)
    if (
        hashlib.sha256((data / "results.tar.gz").read_bytes()).hexdigest()
        != archive["archive_sha256"]
    ):
        raise ValueError("DQN Zoo archive hash mismatch")
    live = spec["live"]
    source("arff", live["repository"], live["commit"], "classification", args.check)
    source("aeon", extra["aeon_source"], extra["aeon_revision"], "aeon/datasets/data", args.check)


if __name__ == "__main__":
    main()
