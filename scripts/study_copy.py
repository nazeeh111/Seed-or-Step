"""Make a separate, resumable measurement directory from tracked study code.

Never remove a first run or write new measurements into the publication tree.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = (
    "docs/replication.md",
    "data/selection.json",
    "data/live_manifest.json",
    "data/reviewed-replay.json",
    "data/numeric-replay.json",
    "data/DQN-Zoo-LICENSE",
    "data/zoo.csv",
    "verify.py",
    "verify_choice.py",
    "verify_power.py",
    "pyproject.toml",
    "requirements-study.txt",
    "requirements.txt",
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="repeat", help="an unused subdirectory name inside work")
    args = p.parse_args()
    if not args.name.isidentifier():
        p.error("use a simple identifier as the run name")
    out = ROOT / "work" / args.name
    checked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).split(bytes([0]))
    paths = [s.decode() for s in checked if s]
    keep = [s for s in paths if s.startswith(("study/", "seedstep/", "scripts/")) or s in FIXED]
    if not set(FIXED) <= set(keep):
        raise RuntimeError("incomplete source")
    marker = out / "inputs.json"
    inventory = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in keep}
    if out.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != inventory:
            raise ValueError("unrelated or changed run directory, use another name")
        for s, fingerprint in inventory.items():
            if hashlib.sha256((out / s).read_bytes()).hexdigest() != fingerprint:
                raise ValueError("source drift in repeat")
    else:
        out.mkdir(parents=True)
        for s in keep:
            dest = out / s
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / s, dest)
        (out / "work").mkdir()
        marker.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    for folder in ("arff", "aeon", "dqn_zoo"):
        target = ROOT / "work" / folder
        link = out / "work" / folder
        if target.is_dir() and not link.exists():
            link.symlink_to(target.resolve(), target_is_directory=True)
        elif link.exists() and target.exists() and not link.samefile(target):
            raise ValueError("mismatched sources")
    print(out)


if __name__ == "__main__":
    main()
