"""Tests for PDF text clean-up: the parts that decide what the retriever ever gets to see.

    python -m unittest discover -s tests

No models and no llama.cpp build are needed.
"""
from __future__ import annotations

import os
import shutil
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymupdf

from rag import ingest
from rag.ingest import (IngestError, Page, image_coverage, normalize, parse_pdf, repair_hyphenation,
                        strip_headers_footers, vocabulary)


def pdf_with(tmp: str, pages: list[str], name: str = "doc.pdf") -> str:
    doc = pymupdf.open()
    for body in pages:
        page = doc.new_page(width=595, height=842)
        for i, line in enumerate(body.split("\n")):
            page.insert_text((40, 50 + i * 13), line, fontname="helv", fontsize=9)
    path = os.path.join(tmp, name)
    doc.save(path)
    doc.close()
    return path


class TestNormalize(unittest.TestCase):
    def test_collapses_whitespace_and_soft_hyphens(self):
        self.assertEqual(normalize("a  \t b c"), "a b c")
        self.assertEqual(normalize("pay­ment"), "payment")
        self.assertEqual(normalize("a\r\nb"), "a\nb")
        self.assertEqual(normalize("a\n\n\n\n\nb"), "a\n\nb")

    def test_leaves_line_break_hyphens_for_the_document_pass(self):
        self.assertEqual(normalize("pay-\nment"), "pay-\nment")


class TestHyphenation(unittest.TestCase):
    def test_joins_a_word_the_document_writes_elsewhere(self):
        vocab = vocabulary(["the payment was late"])
        self.assertEqual(repair_hyphenation("pay-\nment", vocab), "payment")

    def test_keeps_a_hyphen_when_both_halves_are_words(self):
        vocab = vocabulary(["well informed and known to be self reliant, employed since May"])
        self.assertEqual(repair_hyphenation("well-\nknown", vocab), "well-known")
        self.assertEqual(repair_hyphenation("self-\nemployed", vocab), "self-employed")

    def test_joins_when_the_document_says_nothing_either_way(self):
        self.assertEqual(repair_hyphenation("pay-\nment", set()), "payment")

    def test_leaves_numbers_alone(self):
        self.assertEqual(repair_hyphenation("2024-\n2025", vocabulary(["2024 2025"])), "2024-\n2025")

    def test_end_to_end_through_parse_pdf(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = pdf_with(tmp, ["A well-\nknown borrower.\nThe payment is late.\nTotal pay-\nment due."])
            text = parse_pdf(path).pages[0].text
            self.assertIn("well-known", text)
            self.assertIn("payment is late", text)
            self.assertNotIn("wellknown", text)


_TOPICS = ["interest", "escrow", "overtime", "insurance", "arbitration", "renewal", "deposits",
           "penalties", "notices", "assignment", "indemnity", "severance", "warranties"]


def body(page_number: int, lines: int = 8) -> str:
    """A page body that is neither identical across pages nor tied to the page number.

    Both of those would make it a running header by definition, which is what the stripper looks for.
    """
    return "\n".join(
        f"The clause on {_TOPICS[(page_number * 5 + j) % len(_TOPICS)]} states the agreed terms apply"
        for j in range(lines)
    )


class TestHeadersFooters(unittest.TestCase):
    def test_strips_a_header_whose_number_changes(self):
        pages = [Page(i, f"ACME Bank Statement - Page {i} of 5\n{body(i)}", False) for i in range(1, 6)]
        self.assertEqual([p.text for p in strip_headers_footers(pages)], [body(i) for i in range(1, 6)])

    def test_strips_a_folio_style_header(self):
        pages = [Page(i, f"Ledger of the Grumbling Fountain - folio {i}\n{body(i)}", False)
                 for i in range(1, 11)]
        self.assertEqual([p.text for p in strip_headers_footers(pages)], [body(i) for i in range(1, 11)])

    def test_strips_a_fixed_header_and_a_bare_page_number(self):
        pages = [Page(i, f"ACME Bank Statement\n{body(i)}\n{i}", False) for i in range(1, 6)]
        self.assertEqual([p.text for p in strip_headers_footers(pages)], [body(i) for i in range(1, 6)])

    def test_keeps_a_repeated_money_line_that_only_looks_like_a_header(self):
        # Five payslips in one PDF: "Net Pay" sits at a page edge on every page but carries data.
        pages = [Page(i, f"Employee {i}\n{body(i)}\nNet Pay $3,{i}00.45", False) for i in range(1, 6)]
        for page in strip_headers_footers(pages):
            self.assertIn("Net Pay", page.text)

    def test_keeps_a_money_amount_that_equals_its_page_number(self):
        # Page 4's footer is "$4.00": the page number appears, but nothing else repeats that shape.
        amounts = {1: "$912.50", 2: "$77.10", 3: "$8.25", 4: "$4.00", 5: "$640.00"}
        pages = [Page(i, f"Invoice {i}\n{body(i)}\nAmount due {amounts[i]}", False) for i in range(1, 6)]
        self.assertIn("Amount due $4.00", strip_headers_footers(pages)[3].text)

    def test_keeps_a_long_line_that_merely_mentions_the_page_number(self):
        pages = [Page(i, f"{body(i)}\nThe parties agree that clause {i} of this schedule governs any "
                         f"dispute arising under section {i} of the master agreement.", False)
                 for i in range(1, 8)]
        self.assertIn("master agreement", strip_headers_footers(pages)[0].text)

    def test_keeps_body_text_in_a_short_document(self):
        pages = [Page(1, "Only page\nBody", False), Page(2, "Only page\nOther", False)]
        self.assertEqual(len(strip_headers_footers(pages)), 2)


STAMP = "Scanned by OfficeScan 3000 on 2026-11-01 for ACME Mortgage Incorporated, Atlanta"


class TestOcrTrigger(unittest.TestCase):
    """The case that mattered: a scan whose text layer holds only a scanner stamp."""

    def setUp(self):
        self.calls = []
        self._real_ocr = ingest._ocr

    def tearDown(self):
        ingest._ocr = self._real_ocr

    def _count_calls(self, result: str | None = None):
        real = self._real_ocr

        def fake_ocr(page):
            self.calls.append(1)
            return real(page) if result is None else result

        ingest._ocr = fake_ocr

    def _page_with_image(self, tmp: str, digital_text: str, coverage: float) -> str:
        """A page carrying `digital_text` in its text layer and a picture of a payslip over `coverage`.

        The picture keeps the page's aspect ratio, so its text is as readable as a real scan's — a
        stretched one is unreadable and would test nothing.
        """
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((40, 40), digital_text, fontsize=9)
        scan = pymupdf.open()
        inner = scan.new_page(width=595, height=842)
        inner.insert_text((60, 300), "Net Pay: $2,145.30", fontsize=28)
        side = coverage ** 0.5
        page.insert_image(pymupdf.Rect(0, 842 * (1 - side), 595 * side, 842),
                          pixmap=inner.get_pixmap(dpi=120))
        path = os.path.join(tmp, "scan.pdf")
        doc.save(path)
        doc.close()
        return path

    @unittest.skipUnless(shutil.which("tesseract"), "needs the Tesseract binary")
    def test_ocrs_a_mostly_image_page_despite_a_scanner_stamp(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self._count_calls()  # real Tesseract, just counted
            path = self._page_with_image(tmp, STAMP, 0.8)
            doc = parse_pdf(path)
            self.assertTrue(self.calls, "OCR should have run on an image-heavy page")
            self.assertTrue(doc.pages[0].ocr, "the OCR text should have been kept")
            self.assertIn("145", doc.pages[0].text.replace(",", ""), "the scanned amount should be readable")

    def test_keeps_the_text_layer_when_ocr_reads_less(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self._count_calls("smudge")  # a bad scan
            path = self._page_with_image(tmp, STAMP, 0.8)
            doc = parse_pdf(path)
            self.assertTrue(self.calls)
            self.assertFalse(doc.pages[0].ocr)
            self.assertIn("OfficeScan", doc.pages[0].text)

    def test_does_not_ocr_a_normal_text_page(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self._count_calls("should not be used")
            path = pdf_with(tmp, [body(1, lines=40)])
            parse_pdf(path)
            self.assertEqual(self.calls, [])

    def test_does_not_ocr_a_text_page_that_merely_carries_a_logo(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self._count_calls("should not be used")
            path = self._page_with_image(tmp, body(1, lines=30), 0.2)
            parse_pdf(path)
            self.assertEqual(self.calls, [])

    def test_image_coverage_is_a_fraction(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = self._page_with_image(tmp, "stamp", 0.5)
            with pymupdf.open(path) as doc:
                self.assertAlmostEqual(image_coverage(doc[0]), 0.5, delta=0.1)


class TestParsePdf(unittest.TestCase):
    def test_rejects_a_pdf_with_no_text(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            doc.new_page()
            path = os.path.join(tmp, "blank.pdf")
            doc.save(path)
            doc.close()
            ingest._ocr = lambda page: ""  # a blank page stays blank
            with self.assertRaises(IngestError):
                parse_pdf(path)

    def test_rejects_a_file_that_is_not_a_pdf(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "not.pdf")
            with open(path, "w") as fh:
                fh.write("hello")
            with self.assertRaises(IngestError):
                parse_pdf(path)

    def test_pages_are_one_based(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = pdf_with(tmp, [body(1, lines=6), body(2, lines=6)])
            self.assertEqual([p.number for p in parse_pdf(path).pages], [1, 2])


if __name__ == "__main__":
    unittest.main()
