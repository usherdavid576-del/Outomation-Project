"""PDF -> cleaned, 1-based page text, with OCR for scanned or near-empty pages."""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf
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

def _ocr(page: pymupdf.Page) -> str:
    pix = page.get_pixmap(dpi=CONFIG.ocr_dpi)
    with Image.open(io.BytesIO(pix.tobytes("png"))) as image:
        return pytesseract.image_to_string(image, lang=CONFIG.ocr_lang)


def image_coverage(page: pymupdf.Page) -> float:
    """Fraction of the page covered by images (overlaps counted once, capped at 1.0)."""
    try:
        boxes = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    except Exception:  # pragma: no cover - depends on the PDF's internals
        return 0.0
    area = abs(page.rect.get_area())
    if not boxes or area <= 0:
        return 0.0
    covered = 0.0
    for i, box in enumerate(boxes):
        box = box & page.rect
        if box.is_empty:
            continue
        overlap = sum(abs((box & other).get_area()) for other in boxes[:i] if not (box & other).is_empty)
        covered += max(0.0, abs(box.get_area()) - overlap)
    return min(1.0, covered / area)


def extract_page_text(page: pymupdf.Page) -> tuple[str, bool]:
    """Return (text, used_ocr).

    OCR runs when the text layer is missing or nearly empty, and also when images cover most of the
    page while the text layer stays short — a scan whose only digital text is a scanner stamp or a
    DocuSign envelope id. The OCR result is kept only if it is longer than the text layer.
    """
    text = page.get_text("text") or ""
    stripped = len(text.strip())
    if stripped >= CONFIG.ocr_min_chars:
        # Enough digital text to look like a real text layer; only a mostly-image page is suspect.
        if stripped >= CONFIG.ocr_image_max_chars or image_coverage(page) < CONFIG.ocr_image_coverage:
            return text, False
        try:
            ocr_text = _ocr(page)
        except Exception as exc:  # a scan we cannot read is no reason to drop the digital text
            log.warning("OCR of an image-heavy page failed (%s); keeping its text layer", exc)
            return text, False
    else:
        try:
            ocr_text = _ocr(page)
        except pytesseract.TesseractNotFoundError as exc:
            raise IngestError("a page needs OCR but Tesseract is not installed (see README)") from exc
        except Exception as exc:
            raise IngestError(f"a page needs OCR but Tesseract failed ({exc})") from exc
    if len(ocr_text.strip()) > stripped:
        return ocr_text, True
    return text, False


# ---------------------------------------------------------------- cleaning

_SPACES = re.compile(r"[ \t ]+")
# "pay-\nment" -> "payment", but "well-\nknown" -> "well-known": see repair_hyphenation.
_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_WORD = re.compile(r"[A-Za-z]{2,}")
_EDGE_LINES = 2


def normalize(text: str) -> str:
    text = text.replace("­", "").replace("\r", "")
    text = _SPACES.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def vocabulary(texts: list[str]) -> set[str]:
    return {w.lower() for text in texts for w in _WORD.findall(text)}


def repair_hyphenation(text: str, vocab: set[str]) -> str:
    """Join words broken across lines, keeping the hyphens that belong to the word.

    A PDF breaks a word at a line end ("pay-\\nment"), but a real compound can fall there too
    ("well-\\nknown"). The document's own vocabulary decides: prefer the joined form when the document
    writes it elsewhere, keep the hyphen when both halves are words in their own right, else join.
    """
    def fix(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        if (left + right).lower() in vocab:
            return left + right
        if left.lower() in vocab and right.lower() in vocab:
            return f"{left}-{right}"
        return left + right

    return _HYPHEN_BREAK.sub(fix, text)


def _is_page_number(line: str, number: int) -> bool:
    return re.fullmatch(rf"(page\s*)?{number}(\s*(of|/)\s*\d+)?", line.strip(), re.I) is not None


_MAX_RUNNING_LINE = 90  # a running header or footer is short; a sentence that cites a page is not


def _page_number_skeletons(line: str, number: int) -> set[str]:
    """Forms of `line` with the page's own number masked as '#'; empty if the number does not occur.

    "Ledger - folio 137" on page 137 gives "Ledger - folio #", which every other page shares. Each
    occurrence is masked on its own as well as all together, so "Page 5 of 5" still matches the
    "Page # of 5" that pages 1-4 produce. A money amount is left alone unless it equals the page
    number on its own, and long lines are never candidates.
    """
    line = line.strip()
    if not line or len(line) > _MAX_RUNNING_LINE:
        return set()
    spans = [m.span() for m in re.finditer(rf"(?<!\d){number}(?!\d)", line)]
    if not spans:
        return set()
    forms = {re.sub(rf"(?<!\d){number}(?!\d)", "#", line)}
    if len(spans) > 1:
        forms |= {line[:start] + "#" + line[end:] for start, end in spans}
    return forms


def _edge_indexes(lines: list[str]) -> set[int]:
    n = len(lines)
    return set(range(min(_EDGE_LINES, n))) | set(range(max(0, n - _EDGE_LINES), n))


def strip_headers_footers(pages: list[Page]) -> list[Page]:
    """Remove page numbers and running headers/footers.

    Only the first/last few lines of each page are candidates, so repeated *body* text (table labels
    like "Net Pay") is never touched. A line counts as a running header/footer when it sits at a page
    edge on at least 60% of pages (and at least 3), either word for word or once the page's own number
    is masked — "Statement - Page 3 of 9" and "folio 137" repeat only in that second sense.
    """
    split = [p.text.split("\n") for p in pages]
    repeated: set[str] = set()
    repeated_skeletons: set[str] = set()
    if len(pages) >= 3:
        counts: Counter[str] = Counter()
        skeletons: Counter[str] = Counter()
        for page, lines in zip(pages, split, strict=True):
            edge_lines = {lines[i].strip() for i in _edge_indexes(lines) if lines[i].strip()}
            counts.update(edge_lines)
            for line in edge_lines:
                skeletons.update(_page_number_skeletons(line, page.number))
        threshold = max(3, round(0.6 * len(pages)))
        repeated = {line for line, n in counts.items() if n >= threshold}
        repeated_skeletons = {s for s, n in skeletons.items() if n >= threshold}

    cleaned = []
    for page, lines in zip(pages, split, strict=True):
        edges = _edge_indexes(lines)
        kept = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            drop = i in edges and (
                stripped in repeated
                or _is_page_number(line, page.number)
                or bool(_page_number_skeletons(stripped, page.number) & repeated_skeletons)
            )
            if not drop:
                kept.append(line)
        text = "\n".join(kept).strip()
        if text:
            cleaned.append(Page(page.number, text, page.ocr))
    return cleaned


# ---------------------------------------------------------------- entry point

def parse_pdf(path: str) -> ParsedDocument:
    """Extract and clean every page of one PDF. Raises IngestError with a user-facing reason."""
    name = os.path.basename(path)
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # corrupt / not a PDF
        raise IngestError(f"could not open file ({exc})") from exc

    with doc:
        if doc.needs_pass:
            raise IngestError("PDF is password-protected")
        if len(doc) > CONFIG.max_pages:
            raise IngestError(f"PDF has {len(doc)} pages; the limit is {CONFIG.max_pages} (RAG_MAX_PAGES)")
        pages = []
        for index, page in enumerate(doc):
            text, used_ocr = extract_page_text(page)
            text = normalize(text)
            if text:
                pages.append(Page(index + 1, text, used_ocr))

    # Hyphenation is repaired once the whole document is known, so its own vocabulary can decide.
    vocab = vocabulary([p.text for p in pages])
    pages = [Page(p.number, repair_hyphenation(p.text, vocab), p.ocr) for p in pages]
    pages = strip_headers_footers(pages)
    if not pages:
        raise IngestError("no readable text found")
    log.info("Parsed %s: %d pages (%d OCR)", name, len(pages), sum(p.ocr for p in pages))
    return ParsedDocument(doc_id=file_digest(path), source_file=name, pages=pages)
