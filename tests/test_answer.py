"""Tests for the generation half: citations, refusals, the relevance gate, and follow-ups.

The LLM is replaced by a stub, so no llama.cpp build or model download is needed.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core.schema import TextNode

from rag import answer as answer_module
from rag import llm
from rag.answer import (IDK, SOURCES_SEPARATOR, answer_body, answer_stream, build_prompt,
                        format_sources, is_refusal, needs_condensing, page_label,
                        parse_citations, source_label)
from rag.config import CONFIG
from rag.knowledge_base import Hit


def hit(text="Net pay is $2,145.30.", file="pay.pdf", page=1, rerank=0.9, display=None) -> Hit:
    meta = {"source_file": file, "display_name": display or file, "page_start": page, "page_end": page}
    return Hit(TextNode(text=text, metadata=meta, excluded_llm_metadata_keys=list(meta)),
               score=rerank, dense_score=0.5, rerank_score=rerank)


class FakeKB:
    def __init__(self, hits, empty=False):
        self._hits = hits
        self.is_empty = empty

    def retrieve(self, query, top_k, files=None, mode="hybrid_rerank"):
        self.last_query = query
        return self._hits[:top_k]


class StubLLM:
    """Stands in for llama.cpp: records prompts and replays canned replies."""

    def __init__(self, reply="Net pay is $2,145.30 [1]."):
        self.reply, self.prompts = reply, []

    def install(self, test):
        test.addCleanup(setattr, llm, "chat_stream", llm.chat_stream)
        test.addCleanup(setattr, llm, "chat", llm.chat)
        test.addCleanup(setattr, llm, "count_tokens", llm.count_tokens)
        llm.count_tokens = lambda text: max(1, len(text) // 4)
        llm.chat_stream = self._stream
        llm.chat = lambda prompt, max_tokens, temperature: "".join(self._stream(prompt, max_tokens, temperature))
        return self

    def _stream(self, prompt, max_tokens, temperature):
        self.prompts.append(prompt)
        yield self.reply


def final(stream) -> str:
    """The last chunk a stream yields, which is the complete answer."""
    out = ""
    for partial in stream:
        out = partial
    return out


class TestCitationParsing(unittest.TestCase):
    def test_reads_every_format_the_model_actually_uses(self):
        for text, expected in [
            ("Net pay is $5 [1].", [1]),
            ("Net pay is $5 [1][2].", [1, 2]),
            ("Net pay is $5 [1, 2].", [1, 2]),
            ("Net pay is $5 [1; 3].", [1, 3]),
            ("Net pay is $5 [1-3].", [1, 2, 3]),
            ("Net pay is $5 [2–3].", [2, 3]),
            ("Net pay is $5 (Excerpt 1).", [1]),
            ("Net pay is $5, see excerpts 2 and 3.", [2, 3]),
            ("Net pay is $5.", []),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_citations(text, 5), expected)

    def test_ignores_numbers_outside_the_excerpt_range(self):
        self.assertEqual(parse_citations("Covering [2024-2025] and [9].", 3), [])

    def test_sources_block_lists_only_cited_excerpts(self):
        used = [hit(page=1), hit(page=2), hit(page=3)]
        block = format_sources(used, "Net pay is $5 [1, 3].")
        self.assertIn("**Sources cited**", block)
        self.assertIn("p. 1", block)
        self.assertIn("p. 3", block)
        self.assertNotIn("p. 2", block)

    def test_sources_block_flags_an_uncited_answer(self):
        self.assertIn("did not cite any", format_sources([hit()], "Net pay is $5."))

    def test_shows_the_disambiguated_name(self):
        self.assertIn("statement.pdf (2)",
                      format_sources([hit(file="statement.pdf", display="statement.pdf (2)")], "x [1]"))
        self.assertEqual(source_label({"source_file": "a.pdf"}), "a.pdf")


class TestRefusalDetection(unittest.TestCase):
    def test_recognises_a_refusal(self):
        for text in [IDK, IDK.lower(), f'  "{IDK}"  ', IDK.rstrip("."), f"{IDK} The excerpts cover rates."]:
            with self.subTest(text=text):
                self.assertTrue(is_refusal(text))

    def test_recognises_the_refusals_the_model_actually_produced(self):
        # Every one of these was graded "answered an unanswerable question" by the old detector.
        for text in [
            # our own italic note, appended after the refusal, pushed it past a length cut-off
            f"{IDK}\n\n_Weak keyword/semantic match (top excerpt scored 0.000); check the cited pages._",
            # a refusal that restates the gap
            f"{IDK} There is no information about the archivist's phone number in any of the excerpts.",
            # the model punctuating every word, with citations stapled on
            "I. don't. know. based. on. the. provided. documents. [1] [2] [3]",
            # a curly apostrophe
            "I don\u2019t know based on the provided documents.",
        ]:
            with self.subTest(text=text[:50]):
                self.assertTrue(is_refusal(text))

    def test_does_not_treat_a_partial_answer_as_a_refusal(self):
        text = ("The key is VELVET-OTTER-4729 [1]. As for the expiry date, "
                "I don't know based on the provided documents.")
        self.assertFalse(is_refusal(text))

    def test_the_body_excludes_what_the_app_appended(self):
        full = (f"{IDK}\n\n_Weak keyword/semantic match (top excerpt scored 0.013); check the cited "
                f"pages._\n\n_Searched for: what is the key_")
        self.assertEqual(answer_body(full), IDK)
        self.assertEqual(answer_body(f"The key is X [1].{SOURCES_SEPARATOR}**Sources cited**\n- [1] a.pdf"),
                         "The key is X [1].")

    def test_an_italic_sentence_from_the_model_is_not_mistaken_for_a_note(self):
        # Only trailing paragraphs are dropped, so a single-paragraph answer survives intact.
        self.assertEqual(answer_body("_The key is X [1]._"), "_The key is X [1]._")

    def test_a_partial_answer_keeps_its_sources(self):
        stub = StubLLM("The key is VELVET-OTTER-4729 [1]. As for the date, "
                       + IDK).install(self)
        out = final(answer_stream(FakeKB([hit()]), "What is the key and when does it expire?"))
        self.assertIn("**Sources cited**", out)
        self.assertTrue(stub.prompts)


class TestRelevanceGate(unittest.TestCase):
    def test_a_weak_match_is_answered_with_a_caveat_by_default(self):
        self.assertEqual(CONFIG.min_rerank_score, 0.0, "the hard cutoff ships off")
        stub = StubLLM().install(self)
        out = final(answer_stream(FakeKB([hit(rerank=0.0006)]), "whats the hiden kee in the archive"))
        self.assertEqual(len(stub.prompts), 1, "the model should still be asked")
        self.assertIn("Weak", out)
        self.assertNotIn(IDK, out)

    def test_a_strong_match_gets_no_caveat(self):
        StubLLM().install(self)
        self.assertNotIn("Weak", final(answer_stream(FakeKB([hit(rerank=0.9)]), "What is net pay?")))

    def test_an_explicit_cutoff_still_refuses_without_calling_the_model(self):
        stub = StubLLM().install(self)
        # CONFIG is a frozen dataclass, so both the change and its undo bypass __setattr__.
        self.addCleanup(object.__setattr__, answer_module.CONFIG, "min_rerank_score", CONFIG.min_rerank_score)
        object.__setattr__(answer_module.CONFIG, "min_rerank_score", 0.5)
        out = final(answer_stream(FakeKB([hit(rerank=0.01)]), "What is the Wi-Fi password?"))
        self.assertEqual(stub.prompts, [], "a hard cutoff should skip the slow model call")
        self.assertIn(IDK, out)
        self.assertIn("RAG_MIN_RERANK_SCORE", out)

    def test_nothing_retrieved_still_refuses(self):
        stub = StubLLM().install(self)
        out = final(answer_stream(FakeKB([]), "What is net pay?"))
        self.assertIn(IDK, out)
        self.assertEqual(stub.prompts, [])


class TestPrompt(unittest.TestCase):
    def test_fits_excerpts_into_the_context_budget(self):
        StubLLM().install(self)
        prompt, used = build_prompt("What is net pay?", [hit(text="word " * 500) for _ in range(50)])
        self.assertLess(len(used), 50, "the budget should stop before the context window does")
        self.assertGreater(len(used), 1)
        self.assertIn("QUESTION: What is net pay?", prompt)
        self.assertIn(f"[{len(used)}] (", prompt, "every kept excerpt is numbered")
        self.assertNotIn(f"[{len(used) + 1}] (", prompt, "nothing beyond the budget is included")

    def test_numbers_excerpts_from_one(self):
        StubLLM().install(self)
        prompt, _ = build_prompt("q", [hit(page=7), hit(page=9)])
        self.assertIn("[1] (pay.pdf, p. 7)", prompt)
        self.assertIn("[2] (pay.pdf, p. 9)", prompt)

    def test_page_label_covers_a_range(self):
        self.assertEqual(page_label({"page_start": 3, "page_end": 3}), "p. 3")
        self.assertEqual(page_label({"page_start": 3, "page_end": 4}), "pp. 3–4")


class TestFollowUps(unittest.TestCase):
    def test_only_rewrites_questions_that_need_it(self):
        for question in ["what about overtime?", "and the deposit?", "Is it refundable?", "overtime?"]:
            self.assertTrue(needs_condensing(question), question)
        for question in ["What is the borrower's total monthly payment?",
                         "How much does lender's title insurance cost?"]:
            self.assertFalse(needs_condensing(question), question)

    def test_skips_the_extra_model_call_for_a_standalone_question(self):
        stub = StubLLM().install(self)
        history = [{"role": "user", "content": "What is net pay?"},
                   {"role": "assistant", "content": "$2,145.30"}]
        final(answer_stream(FakeKB([hit()]), "What is the employer's address on the statement?", history))
        self.assertEqual(len(stub.prompts), 1, "one call to answer, none to rewrite")

    def test_rewrites_a_referential_follow_up(self):
        stub = StubLLM("Does overtime appear on the statement?").install(self)
        kb = FakeKB([hit()])
        history = [{"role": "user", "content": "What is net pay?"},
                   {"role": "assistant", "content": f"$2,145.30{SOURCES_SEPARATOR}**Sources cited**"}]
        out = final(answer_stream(kb, "what about overtime?", history))
        self.assertEqual(len(stub.prompts), 2, "one call to rewrite, one to answer")
        self.assertEqual(kb.last_query, "Does overtime appear on the statement?")
        self.assertIn("Searched for:", out)


class TestNothingRetrieved(unittest.TestCase):
    """An empty result set must explain itself rather than look like a gap in the documents."""

    def test_a_file_filter_that_matches_nothing_says_so(self):
        StubLLM().install(self)
        out = final(answer_stream(FakeKB([]), "net pay?", files=["w2.pdf"]))
        self.assertIn("w2.pdf", out)
        self.assertIn("file filter", out)
        self.assertNotIn(IDK, out)

    def test_an_unfiltered_search_with_no_results_still_refuses(self):
        StubLLM().install(self)
        out = final(answer_stream(FakeKB([]), "net pay?"))
        self.assertIn(IDK, out)

    def test_an_empty_knowledge_base_asks_for_an_upload(self):
        out = final(answer_stream(FakeKB([], empty=True), "net pay?"))
        self.assertIn("Process & Index", out)


if __name__ == "__main__":
    unittest.main()
