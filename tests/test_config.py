"""Settings validation: a bad value must fail at import with the variable's name in the message.

The alternative is what this replaced — an unhelpful failure deep inside a model call, or worse, no
failure at all and quietly degraded retrieval.
"""
from __future__ import annotations

import logging
import os
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.config import CONFIG, Config, _validate


def broken(**overrides) -> Config:
    return replace(CONFIG, **overrides)


class TestValidation(unittest.TestCase):
    def test_the_shipped_defaults_are_valid(self):
        _validate(CONFIG)  # must not raise

    def test_each_bad_value_is_named_in_the_message(self):
        cases = {
            "RAG_CHUNK_OVERLAP": {"chunk_overlap": 400},
            "RAG_CHUNK_SIZE": {"chunk_size": 16},
            "RAG_MAX_TOP_K": {"max_top_k": 1, "default_top_k": 5},
            "RAG_CANDIDATE_POOL": {"candidate_pool": 2},
            "RAG_N_CTX": {"n_ctx": 512, "max_tokens": 512},
            "RAG_MIN_RERANK_SCORE": {"min_rerank_score": 1.5},
            "RAG_LOW_CONFIDENCE_SCORE": {"low_confidence_score": -0.1},
            "RAG_OCR_IMAGE_COVERAGE": {"ocr_image_coverage": 50.0},
            "RAG_MAX_PAGES": {"max_pages": 0},
            "RAG_MAX_UPLOAD_MB": {"max_upload_mb": 0},
            "RAG_MAX_TOKENS": {"max_tokens": 0},
            "RAG_TEMPERATURE": {"temperature": -1.0},
            "RAG_OCR_DPI": {"ocr_dpi": 10},
        }
        for variable, overrides in cases.items():
            with self.subTest(variable=variable):
                with self.assertRaises(ValueError) as caught:
                    _validate(broken(**overrides))
                self.assertIn(variable, str(caught.exception))

    def test_every_problem_is_reported_at_once(self):
        with self.assertRaises(ValueError) as caught:
            _validate(broken(chunk_size=16, max_pages=0))
        message = str(caught.exception)
        self.assertIn("RAG_CHUNK_SIZE", message)
        self.assertIn("RAG_MAX_PAGES", message)

    def test_a_chunk_size_the_embedding_model_would_truncate_warns_but_runs(self):
        with self.assertLogs("rag.config", level="WARNING") as logged:
            _validate(broken(chunk_size=900, chunk_overlap=60))
        self.assertIn("512", logged.output[0])

    def test_a_chunk_size_within_the_limit_is_silent(self):
        logger = logging.getLogger("rag.config")
        with self.assertNoLogs(logger, level="WARNING"):
            _validate(CONFIG)


if __name__ == "__main__":
    unittest.main()
