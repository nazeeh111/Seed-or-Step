"""Package minimal arXiv sources and compile from a checked extraction, without shell escape."""

import gzip
import hashlib
import io
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
WORK = ROOT / "work" / "typeset"


def contents():
    todo = ["main.tex"]
    items = {}
    while todo:
        name = todo.pop()
        if name in items:
            continue
        path = PAPER / name
        if not path.resolve().is_relative_to(PAPER.resolve()) or path.is_symlink():
            raise ValueError("nonlocal input")
        data = path.read_bytes()
        items[name] = data
        if name.endswith(".tex"):
            source = data.decode()
            todo.extend(z + ".tex" for z in re.findall(r"\\input\{([\w-]+)\}", source))
            todo.extend(re.findall(r"\\includegraphics(?:\[[^\]]+\])?\{([\w./-]+)\}", source))
    return items


def archive(items):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as data:
        for filename, raw in sorted(items.items()):
            info = tarfile.TarInfo(filename)
            info.mode = 0o644
            info.size = len(raw)
            info.mtime = 0
            data.addfile(info, io.BytesIO(raw))
    return gzip.compress(buffer.getvalue(), mtime=0)


def build():
    items = contents()
    compressed = archive(items)
    WORK.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="source-", dir=WORK))
    print("Fresh source directory", folder, flush=True)
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:gz") as bundle:
        if set(bundle.getnames()) != set(items):
            raise ValueError("archive membership")
        for entry in bundle:
            rel = Path(entry.name)
            if not entry.isfile() or rel.is_absolute() or ".." in rel.parts:
                raise ValueError("not a local source file")
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.extractfile(entry).read())
            if target.read_bytes() != items[entry.name]:
                raise ValueError("source mismatch")
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1797724800", "TZ": "UTC"}
    env.pop("TEXINPUTS", None)
    command = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-no-shell-escape",
        "-halt-on-error",
        "main.tex",
    ]
    for i in range(3):
        transcript = folder / f"pass-{i + 1}.txt"
        with transcript.open("wb") as log:
            subprocess.run(
                command, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    text = (folder / "main.log").read_text(errors="replace")
    issues = [
        s
        for s in text.splitlines()
        if "Warning:" in s or s.startswith(("Overfull", "Missing character", "!"))
    ]
    if issues:
        raise ValueError("\n".join(issues))
    pdf = (folder / "main.pdf").read_bytes()
    for name, blob in (("main.pdf", pdf), ("source.tar.gz", compressed)):
        path = PAPER / name
        if not path.exists() or path.read_bytes() != blob:
            tmp = folder / (name + ".checked")
            tmp.write_bytes(blob)
            tmp.replace(path)
        print(name, len(blob), hashlib.sha256(blob).hexdigest())
    print("Bundled", len(items), "inputs")


if __name__ == "__main__":
    build()
