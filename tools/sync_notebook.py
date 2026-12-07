#!/usr/bin/env python3
"""Keep Full_RAG_UI_v2.ipynb's `%%writefile` cells identical to the files in this repository.

The notebook carries its own copy of every module so a Colab runtime can write them to disk without
cloning. That copy drifts the moment a module is edited, and a drifted notebook silently ships the
old code. `tests/test_notebook_sync.py` fails when they differ; this script fixes them.

    python tools/sync_notebook.py            # rewrite the cells from the files on disk
    python tools/sync_notebook.py --check    # report drift, change nothing (exit 1 if any)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Full_RAG_UI_v2.ipynb"
MAGIC = "%%writefile "


def cell_source(cell: dict) -> str:
    return "".join(cell["source"])


def embedded_files(notebook: dict) -> list[tuple[int, str, str]]:
    """(cell index, path it writes, body it would write) for every %%writefile cell."""
    out = []
    for i, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = cell_source(cell)
        if source.startswith(MAGIC):
            header, _, body = source.partition("\n")
            out.append((i, header[len(MAGIC):].strip(), body))
    return out


def drift(notebook: dict) -> list[str]:
    problems = []
    for _, path, body in embedded_files(notebook):
        target = ROOT / path
        if not target.exists():
            problems.append(f"{path}: in the notebook but not in the repository")
        elif body.rstrip("\n") != target.read_text(encoding="utf-8").rstrip("\n"):
            problems.append(f"{path}: the notebook's copy differs from the file")
    return problems


def sync() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    changed = []
    for index, path, body in embedded_files(notebook):
        target = ROOT / path
        if not target.exists():
            continue
        current = target.read_text(encoding="utf-8").rstrip("\n")
        if body.rstrip("\n") != current:
            source = f"{MAGIC}{path}\n{current}\n"
            notebook["cells"][index]["source"] = source.splitlines(keepends=True)
            changed.append(path)
    if changed:
        NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="report drift instead of fixing it")
    args = parser.parse_args()

    if args.check:
        problems = drift(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
        for problem in problems:
            print(problem)
        print("notebook is in sync" if not problems else f"{len(problems)} file(s) out of sync")
        sys.exit(1 if problems else 0)

    changed = sync()
    print("\n".join(f"updated {c}" for c in changed) if changed else "nothing to update")


if __name__ == "__main__":
    main()
