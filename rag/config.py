"""Central settings. Every value can be overridden with an environment variable (RAG_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass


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
    ocr_lang: str = _str("RAG_OCR_LANG", "eng")
    tesseract_cmd: str = _str("TESSERACT_CMD", "")          # e.g. C:\Program Files\Tesseract-OCR\tesseract.exe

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
    min_rerank_score: float = _float("RAG_MIN_RERANK_SCORE", 0.02)       # below this -> "I don't know"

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


CONFIG = Config()
