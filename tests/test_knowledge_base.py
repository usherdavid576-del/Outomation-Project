"""Chunk metadata, display names and the persisted-index manifest.

These cover the parts of rag.knowledge_base that decide what a citation says and whether an
on-disk index may be reused — neither of which needs an embedding model loaded, so the splitter
is stubbed and the tests stay fast.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import knowledge_base as kb
from rag.config import CONFIG
from rag.ingest import Page, ParsedDocument


class FixedSplitter:
    """Stands in for the SentenceSplitter: splits on blank lines, so chunks are predictable."""

    def split_text(self, text: str) -> list[str]:
        return [part for part in text.split("\n\n") if part.strip()]


def document(*pages: tuple[int, str, bool], name: str = "statement.pdf") -> ParsedDocument:
    return ParsedDocument(doc_id="abc123", source_file=name,
                          pages=[Page(number=n, text=t, ocr=o) for n, t, o in pages])


class TestUniqueDisplayName(unittest.TestCase):
    def test_an_unused_name_is_left_alone(self):
        self.assertEqual(kb.unique_display_name("statement.pdf", set()), "statement.pdf")

    def test_a_clash_gets_a_counter_before_the_extension(self):
        self.assertEqual(kb.unique_display_name("statement.pdf", {"statement.pdf"}), "statement (2).pdf")

    def test_the_counter_skips_names_already_taken(self):
        taken = {"statement.pdf", "statement (2).pdf", "statement (3).pdf"}
        self.assertEqual(kb.unique_display_name("statement.pdf", taken), "statement (4).pdf")

    def test_a_name_with_no_extension_still_works(self):
        self.assertEqual(kb.unique_display_name("report", {"report"}), "report (2)")

    def test_only_the_last_dot_counts_as_the_extension(self):
        self.assertEqual(kb.unique_display_name("2024.q1.pdf", {"2024.q1.pdf"}), "2024.q1 (2).pdf")


class TestChunkMetadata(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, kb, "_splitter", kb._splitter)
        kb._splitter = FixedSplitter()

    def test_a_chunk_records_the_pages_it_actually_spans(self):
        # FixedSplitter splits on the blank line that joins pages, so each page is its own chunk.
        nodes = kb.chunk_document(document((1, "alpha", False), (2, "beta", False)))
        self.assertEqual([(n.metadata["page_start"], n.metadata["page_end"]) for n in nodes],
                         [(1, 1), (2, 2)])

    def test_a_chunk_crossing_a_page_break_reports_the_whole_range(self):
        doc = document((7, "alpha beta", False), (8, "gamma delta", False))
        kb._splitter = type("Whole", (), {"split_text": lambda self, text: [text]})()
        node, = kb.chunk_document(doc)
        self.assertEqual((node.metadata["page_start"], node.metadata["page_end"]), (7, 8))

    def test_the_display_name_is_what_citations_will_show(self):
        doc = document((1, "alpha", False))
        node, = kb.chunk_document(doc, display_name="statement (2).pdf")
        self.assertEqual(node.metadata["display_name"], "statement (2).pdf")
        self.assertEqual(node.metadata["source_file"], "statement.pdf")

    def test_the_display_name_falls_back_to_the_file_name(self):
        node, = kb.chunk_document(document((1, "alpha", False)))
        self.assertEqual(node.metadata["display_name"], "statement.pdf")

    def test_a_chunk_from_an_ocr_page_is_flagged(self):
        doc = document((1, "typed", False), (2, "scanned", True))
        typed, scanned = kb.chunk_document(doc)
        self.assertFalse(typed.metadata["ocr"])
        self.assertTrue(scanned.metadata["ocr"])

    def test_only_the_file_name_is_embedded_with_the_text(self):
        node, = kb.chunk_document(document((1, "alpha", False)))
        embedded = set(node.metadata) - set(node.excluded_embed_metadata_keys)
        self.assertEqual(embedded, {"source_file"})
        self.assertEqual(set(node.excluded_llm_metadata_keys), set(node.metadata))


class TestManifest(unittest.TestCase):
    def test_an_index_built_with_the_same_settings_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            kb._write_manifest(folder)
            kb._check_manifest(folder)  # must not raise

    def test_a_different_chunk_size_is_refused_and_named(self):
        with tempfile.TemporaryDirectory() as folder:
            kb._write_manifest(folder)
            with open(os.path.join(folder, kb.MANIFEST), encoding="utf-8") as fh:
                stored = json.load(fh)
            stored["chunk_size"] = CONFIG.chunk_size + 100
            with open(os.path.join(folder, kb.MANIFEST), "w", encoding="utf-8") as fh:
                json.dump(stored, fh)
            with self.assertRaises(RuntimeError) as caught:
                kb._check_manifest(folder)
            self.assertIn("chunk_size", str(caught.exception))

    def test_a_different_embedding_model_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, kb.MANIFEST), "w", encoding="utf-8") as fh:
                json.dump({**kb._manifest(), "embed_model": "someone/else"}, fh)
            with self.assertRaises(RuntimeError) as caught:
                kb._check_manifest(folder)
            self.assertIn("embed_model", str(caught.exception))

    def test_an_index_with_no_manifest_warns_but_is_allowed_through(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertLogs(kb.log, level="WARNING") as logged:
                kb._check_manifest(folder)  # an index written before manifests existed
            self.assertIn(kb.MANIFEST, logged.output[0])


class TestKeywordTokens(unittest.TestCase):
    def test_numbers_and_apostrophes_survive_tokenising(self):
        self.assertEqual(kb.keyword_tokens("Lender's fee was $1,250.00."),
                         ["lender's", "fee", "was", "1,250.00"])


class TestRankFusion(unittest.TestCase):
    def test_a_chunk_both_searches_found_beats_one_only_the_other_did(self):
        fused = dict(kb._reciprocal_rank_fusion([["dense_only", "both"], ["both"]]))
        self.assertGreater(fused["both"], fused["dense_only"])

    def test_the_merged_ranking_keeps_every_chunk_once(self):
        fused = kb._reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
        self.assertEqual(sorted(node for node, _ in fused), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
