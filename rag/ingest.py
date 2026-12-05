"""PDF -> cleaned, 1-based page text, with OCR for scanned or near-empty pages."""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from .config import CONFIG

log = logging.getLogger(__name__)

if CONFIG.tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = CONFIG.tesseract_cmd


class IngestError(Exception):
    """A file could not be ingested. The message is shown to the user."""


@dataclass
class Page:
    number: int  # 1-based, the way a person cites a page
    text: str
    ocr: bool = False


@dataclass
class ParsedDocument:
    doc_id: str  # hash of the file bytes: stable across sessions and used to skip duplicate uploads
    source_file: str
    pages: list[Page] = field(default_factory=list)

    @property
    def ocr_pages(self) -> int:
        return sum(p.ocr for p in self.pages)


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- extraction

def _ocr(page: fitz.Page) -> str:
    pix = page.get_pixmap(dpi=CONFIG.ocr_dpi)
    with Image.open(io.BytesIO(pix.tobytes("png"))) as image:
        return pytesseract.image_to_string(image, lang=CONFIG.ocr_lang)


def extract_page_text(page: fitz.Page) -> tuple[str, bool]:
    """Return (text, used_ocr).

    OCR runs when the text layer is missing *or* nearly empty — e.g. a scanned page whose only
    real text is a stamped header or page number — and its result is kept if it is longer.
    """
    text = page.get_text("text") or ""
    if len(text.strip()) >= CONFIG.ocr_min_chars:
        return text, False
    try:
        ocr_text = _ocr(page)
    except pytesseract.TesseractNotFoundError as exc:
        raise IngestError("a page needs OCR but Tesseract is not installed (see README)") from exc
    if len(ocr_text.strip()) > len(text.strip()):
        return ocr_text, True
    return text, False


# ---------------------------------------------------------------- cleaning

_SPACES = re.compile(r"[ \t ]+")
_HYPHEN_BREAK = re.compile(r"([a-z])-\n([a-z])")  # "pay-\nment" -> "payment" (lowercase only, keeps "2024-\n2025")
_EDGE_LINES = 2


def normalize(text: str) -> str:
    text = text.replace("­", "").replace("\r", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_page_number(line: str, number: int) -> bool:
    return re.fullmatch(rf"(page\s*)?{number}(\s*(of|/)\s*\d+)?", line.strip(), re.I) is not None


def _edge_indexes(lines: list[str]) -> set[int]:
    n = len(lines)
    return set(range(min(_EDGE_LINES, n))) | set(range(max(0, n - _EDGE_LINES), n))


def strip_headers_footers(pages: list[Page]) -> list[Page]:
    """Remove page numbers and running headers/footers.

    Only the first/last few lines of each page are candidates, so repeated *body* text (table labels
    like "Net Pay") is never touched. A line counts as a running header/footer when it sits at a page
    edge on at least 60% of pages (and at least 3).
    """
    split = [p.text.split("\n") for p in pages]
    repeated: set[str] = set()
    if len(pages) >= 3:
        counts: Counter[str] = Counter()
        for lines in split:
            counts.update({lines[i].strip() for i in _edge_indexes(lines) if lines[i].strip()})
        threshold = max(3, round(0.6 * len(pages)))
        repeated = {line for line, n in counts.items() if n >= threshold}

    cleaned = []
    for page, lines in zip(pages, split):
        edges = _edge_indexes(lines)
        kept = [
            line for i, line in enumerate(lines)
            if not (i in edges and (line.strip() in repeated or _is_page_number(line, page.number)))
        ]
        text = "\n".join(kept).strip()
        if text:
            cleaned.append(Page(page.number, text, page.ocr))
    return cleaned


# ---------------------------------------------------------------- entry point

def parse_pdf(path: str) -> ParsedDocument:
    """Extract and clean every page of one PDF. Raises IngestError with a user-facing reason."""
    name = os.path.basename(path)
    try:
        doc = fitz.open(path)
    except Exception as exc:  # corrupt / not a PDF
        raise IngestError(f"could not open file ({exc})") from exc

    with doc:
        if doc.needs_pass:
            raise IngestError("PDF is password-protected")
        pages = []
        for index, page in enumerate(doc):
            text, used_ocr = extract_page_text(page)
            text = normalize(text)
            if text:
                pages.append(Page(index + 1, text, used_ocr))

    pages = strip_headers_footers(pages)
    if not pages:
        raise IngestError("no readable text found")
    log.info("Parsed %s: %d pages (%d OCR)", name, len(pages), sum(p.ocr for p in pages))
    return ParsedDocument(doc_id=file_digest(path), source_file=name, pages=pages)
