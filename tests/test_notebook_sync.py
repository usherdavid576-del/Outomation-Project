"""The Colab notebook carries a copy of every module; this fails when that copy drifts.

Run `python tools/sync_notebook.py` to fix a failure here.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sync_notebook  # noqa: E402


class TestNotebookSync(unittest.TestCase):
    def test_embedded_modules_match_the_repository(self):
        notebook = json.loads(sync_notebook.NOTEBOOK.read_text(encoding="utf-8"))
        problems = sync_notebook.drift(notebook)
        self.assertEqual(problems, [], "run: python tools/sync_notebook.py")

    def test_the_notebook_still_ships_the_modules_it_needs(self):
        notebook = json.loads(sync_notebook.NOTEBOOK.read_text(encoding="utf-8"))
        written = {path for _, path, _ in sync_notebook.embedded_files(notebook)}
        for required in ["rag/config.py", "rag/ingest.py", "rag/knowledge_base.py", "rag/llm.py",
                         "rag/answer.py", "app.py", "evaluate.py", "requirements.txt"]:
            self.assertIn(required, written)


if __name__ == "__main__":
    unittest.main()
