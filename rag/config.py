"""Central settings. Every value can be overridden with an environment variable (RAG_*)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

log = logging.getLogger(__name__)


def _str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)


def _float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value in (None, "") else float(value)


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    # --- Ingestion / OCR ---
    ocr_dpi: int = _int("RAG_OCR_DPI", 300)                 # PyMuPDF's default (72) is far too low for Tesseract
    ocr_min_chars: int = _int("RAG_OCR_MIN_CHARS", 50)      # OCR pages whose text layer is shorter than this
    # A scanned page often carries a little digital text (a scanner stamp, a DocuSign envelope id) that
    # hides the scan from the rule above. Also OCR a page whose images cover this much of it and whose
    # text layer is still short.
    ocr_image_coverage: float = _float("RAG_OCR_IMAGE_COVERAGE", 0.5)
    ocr_image_max_chars: int = _int("RAG_OCR_IMAGE_MAX_CHARS", 500)
    ocr_lang: str = _str("RAG_OCR_LANG", "eng")
    tesseract_cmd: str = _str("TESSERACT_CMD", "")          # e.g. C:\Program Files\Tesseract-OCR\tesseract.exe
    max_pages: int = _int("RAG_MAX_PAGES", 1000)            # refuse a longer PDF instead of tying up the machine

    # --- Chunking / embeddings ---
    embed_model: str = _str("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_query_instruction: str = _str(
        "RAG_EMBED_QUERY_INSTRUCTION", "Represent this sentence for searching relevant passages: "
    )
    chunk_size: int = _int("RAG_CHUNK_SIZE", 400)           # tokens (BGE tokenizer); BGE truncates past 512
    chunk_overlap: int = _int("RAG_CHUNK_OVERLAP", 60)

    # --- Retrieval ---
    candidate_pool: int = _int("RAG_CANDIDATE_POOL", 20)    # candidates per retriever before fusion / re-ranking
    default_top_k: int = _int("RAG_TOP_K", 5)
    max_top_k: int = _int("RAG_MAX_TOP_K", 10)
    reranker_model: str = _str("RAG_RERANKER", "BAAI/bge-reranker-base")  # "" disables re-ranking
    # Refuse to call the LLM when the top re-rank score is below this. 0 = never refuse on the score
    # alone and let the grounded prompt decide (the default: measured at 0.02, the hard gate threw away
    # 18.9% of questions whose answer had in fact been retrieved — experiments/haystack_50).
    min_rerank_score: float = _float("RAG_MIN_RERANK_SCORE", 0.0)
    # Below this the answer carries a "weak match" caveat, but it is still answered.
    low_confidence_score: float = _float("RAG_LOW_CONFIDENCE_SCORE", 0.02)

    # --- LLM (llama.cpp) ---
    llm_repo: str = _str("RAG_LLM_REPO", "TheBloke/Mistral-7B-Instruct-v0.2-GGUF")
    llm_file: str = _str("RAG_LLM_FILE", "mistral-7b-instruct-v0.2.Q4_K_M.gguf")
    llm_path: str = _str("RAG_LLM_PATH", "")                # local .gguf; overrides repo/file
    n_ctx: int = _int("RAG_N_CTX", 8192)
    n_gpu_layers: int = _int("RAG_GPU_LAYERS", -1)          # -1 = offload everything; ignored by CPU-only builds
    n_threads: int = _int("RAG_THREADS", 0)                 # 0 = llama.cpp default (based on real core count)
    max_tokens: int = _int("RAG_MAX_TOKENS", 512)
    temperature: float = _float("RAG_TEMPERATURE", 0.1)
    condense_followups: bool = _bool("RAG_CONDENSE_FOLLOWUPS", True)

    # --- Storage / server ---
    persist_dir: str = _str("RAG_PERSIST_DIR", "")          # set => one shared on-disk index (private use only)
    host: str = _str("RAG_HOST", "127.0.0.1")
    port: int = _int("RAG_PORT", 7860)
    share: bool = _bool("RAG_SHARE", False)                 # public gradio.live link; requires username/password
    username: str = _str("RAG_USERNAME", "")
    password: str = _str("RAG_PASSWORD", "")
    max_upload_mb: int = _int("RAG_MAX_UPLOAD_MB", 50)      # per-file upload limit


def _validate(config: Config) -> None:
    """Fail at import with a message that names the setting, not deep inside a model call."""
    problems = []
    if config.chunk_overlap >= config.chunk_size:
        problems.append("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
    if config.chunk_size < 32:
        problems.append("RAG_CHUNK_SIZE must be at least 32 tokens")
    if config.max_top_k < config.default_top_k:
        problems.append("RAG_MAX_TOP_K must be at least RAG_TOP_K")
    if config.candidate_pool < config.max_top_k:
        problems.append("RAG_CANDIDATE_POOL must be at least RAG_MAX_TOP_K")
    if config.n_ctx <= config.max_tokens + 256:
        problems.append("RAG_N_CTX must leave room for RAG_MAX_TOKENS plus the prompt")
    if not 0.0 <= config.min_rerank_score <= 1.0:
        problems.append("RAG_MIN_RERANK_SCORE must be between 0 and 1")
    if not 0.0 <= config.low_confidence_score <= 1.0:
        problems.append("RAG_LOW_CONFIDENCE_SCORE must be between 0 and 1")
    if not 0.0 <= config.ocr_image_coverage <= 1.0:
        problems.append("RAG_OCR_IMAGE_COVERAGE is a fraction of the page: it must be between 0 and 1")
    if config.max_pages < 1:
        problems.append("RAG_MAX_PAGES must be at least 1")
    if config.max_upload_mb < 1:
        problems.append("RAG_MAX_UPLOAD_MB must be at least 1")
    if config.max_tokens < 1:
        problems.append("RAG_MAX_TOKENS must be at least 1")
    if config.temperature < 0:
        problems.append("RAG_TEMPERATURE must not be negative")
    if config.ocr_dpi < 72:
        problems.append("RAG_OCR_DPI below 72 is below screen resolution; Tesseract needs 200+")
    if problems:
        raise ValueError("Bad configuration: " + "; ".join(problems))
    # Not an error, because the limit belongs to the embedding model and that is configurable: with
    # the default BGE models anything past 512 tokens is silently dropped from the vector, so the
    # tail of every chunk becomes unsearchable while BM25 still matches it.
    if config.chunk_size > 512:
        log.warning("RAG_CHUNK_SIZE=%d: most sentence-transformer models truncate at 512 tokens, "
                    "which would make the end of each chunk invisible to vector search.",
                    config.chunk_size)


CONFIG = Config()
_validate(CONFIG)
