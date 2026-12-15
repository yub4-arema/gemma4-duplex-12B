"""Prove that `v09/` is untouched: its git tree, its working copy, and its ignored data and work files.

`python check_v09_frozen.py` exits 1 and lists what differs from `v091/v09_frozen.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_ROOT = REPO_ROOT / "v09"
MANIFEST_PATH = REPO_ROOT / "v091" / "v09_frozen.json"


def _git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _files(top: Path) -> list[tuple[str, int, int]]:
    """Every file under `top` as `(relative path, bytes, mtime_ns)`, bytecode caches left out."""
    found: list[tuple[str, int, int]] = []
    for folder, dirs, names in os.walk(top):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(names):
            path = Path(folder) / name
            stat = path.stat()
            found.append((path.relative_to(V09_ROOT).as_posix(), stat.st_size, stat.st_mtime_ns))
    return found


def snapshot() -> dict[str, dict[str, object]]:
    """One digest per ignored folder. Why not hash contents: they are 25 GB, and a write moves the mtime."""
    out: dict[str, dict[str, object]] = {}
    for area in ("data", "work"):
        files = _files(V09_ROOT / area)
        digest = hashlib.sha256(json.dumps(files, ensure_ascii=False).encode("utf-8")).hexdigest()
        out[area] = {"files": len(files), "sha256": digest}
    return out


def problems() -> list[str]:
    frozen = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    found: list[str] = []
    tree = _git("rev-parse", "HEAD:v09")
    if tree != frozen["git_tree"]:
        found.append(f"committed v09 tree is {tree}, frozen at {frozen['git_tree']}")
    dirty = _git("status", "--porcelain", "--", "v09")
    if dirty:
        found.append(f"uncommitted changes in v09:\n{dirty}")
    # Why skip when absent: both folders are gitignored, so a fresh clone or another node has none.
    if all((V09_ROOT / area).is_dir() for area in frozen["ignored"]):
        now = snapshot()
        for area, want in frozen["ignored"].items():
            if now[area] != want:
                found.append(f"v09/{area} changed: {want} -> {now[area]}")
    return found


if __name__ == "__main__":
    found = problems()
    print("\n".join(found) if found else "v09 is untouched")
    sys.exit(1 if found else 0)
