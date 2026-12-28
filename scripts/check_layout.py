#!/usr/bin/env python3
"""Check repository directory layout rule: at most 8 authored code/doc files per directory."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import PurePosixPath

AUTHORED = {".py", ".md", ".qmd", ".sh", ".ts", ".tsx", ".js", ".rs", ".jl", ".ipynb", ".tex", ".typ", ".sql"}
FIXED_NAMES = {
    "__init__.py",
    "__main__.py",
    "conftest.py",
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSE.md",
    "SKILL.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
}
SKIPPED_DIRS = (
    "docs/papers/",
    "docs/vendor/",
    "vendor/",
    "node_modules/",
    "outputs/",
    "data/",
    "slop/",
    ".pi/",
    ".local/",
    "_third_party/",
    "scripts/scratch/",
    "tests/tdd/",
    "tests/temporary/",
)
DATED = re.compile(r"^\d{4}-?\d{2}-?\d{2}")


def _git_files(repo: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", repo, "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [p for p in out.splitlines() if p]


def _first_word(stem: str) -> str:
    stem = re.sub(r"^(test_|\d+_)", "", stem)
    return re.split(r"[_\-.]", stem)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Check that no directory exceeds the authored file limit.")
    ap.add_argument("repo", nargs="?", default=".")
    ap.add_argument("--max", type=int, default=8, help="files allowed in one directory (default 8)")
    args = ap.parse_args()

    by_dir: dict[str, list[PurePosixPath]] = defaultdict(list)
    for path in _git_files(args.repo):
        p = PurePosixPath(path)
        folder = "" if str(p.parent) == "." else f"{p.parent}/"
        if folder.startswith(SKIPPED_DIRS) or any(part.startswith(".") for part in p.parts[:-1]):
            continue
        if p.suffix in AUTHORED and p.name not in FIXED_NAMES:
            by_dir[folder].append(p)

    over: list[tuple[int, str, dict[str, int]]] = []
    for folder, files in sorted(by_dir.items()):
        stems = [f.stem for f in files]
        if sum(bool(DATED.match(s)) for s in stems) >= 0.8 * len(stems):
            continue
        groups = {w: n for w, n in Counter(_first_word(s) for s in stems).items() if n >= 3 and w}
        if len(files) > args.max:
            over.append((len(files), folder or "./", groups))

    print(f"# Layout check: at most {args.max} files in a directory\n")
    if over:
        print("| files | directory | names that share a first word |")
        print("|------:|:----------|:------------------------------|")
        for n, folder, groups in sorted(over, reverse=True):
            fmt = ", ".join(f"{w}_* ({cnt})" for w, cnt in sorted(groups.items(), key=lambda kv: -kv[1])) or "-"
            print(f"| {n} | `{folder}` | {fmt} |")
        return 1
    print("No directory is over the limit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
