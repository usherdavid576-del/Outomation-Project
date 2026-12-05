"""Chunking, the vector + keyword indexes, and hybrid retrieval with cross-encoder re-ranking."""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from rank_bm25 import BM25Okapi

from .config import CONFIG
from .ingest import ParsedDocument

log = logging.getLogger(__name__)

RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")

# ---------------------------------------------------------------- shared models (loaded once per process)

_init_lock = threading.Lock()
_splitter: Optional[SentenceSplitter] = None
_reranker = None


def init_models() -> None:
    """Load the embedding model, its tokenizer-based splitter and the re-ranker (if enabled)."""
    global _splitter, _reranker
    with _init_lock:
        if _splitter is None:
            from transformers import AutoTokenizer

            Settings.embed_model = HuggingFaceEmbedding(
                model_name=CONFIG.embed_model,
                query_instruction=CONFIG.embed_query_instruction,
            )
            # We call llama.cpp directly; this stops LlamaIndex from ever defaulting to OpenAI.
            Settings.llm = None
            # Measure chunks with the embedding model's own tokenizer so no chunk exceeds its 512-token limit.
            tokenizer = AutoTokenizer.from_pretrained(CONFIG.embed_model)
            _splitter = SentenceSplitter(
                chunk_size=CONFIG.chunk_size,
                chunk_overlap=CONFIG.chunk_overlap,
                tokenizer=tokenizer.tokenize,
            )
        if CONFIG.reranker_model and _reranker is None:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(CONFIG.reranker_model)


# ---------------------------------------------------------------- chunking

def chunk_document(doc: ParsedDocument) -> list[TextNode]:
    """Split a document into overlapping chunks that may span page breaks, tagging each with its page range."""
    assert _splitter is not None, "call init_models() first"
    sep = "\n\n"
    spans: list[tuple[int, int, int]] = []  # (start, end, page_number) in the joined text
    cursor = 0
    for page in doc.pages:
        spans.append((cursor, cursor + len(page.text), page.number))
        cursor += len(page.text) + len(sep)
    full_text = sep.join(p.text for p in doc.pages)
    ocr_pages = {p.number for p in doc.pages if p.ocr}

    nodes = []
    search_from = 0
    for i, chunk in enumerate(_splitter.split_text(full_text)):
        start = full_text.find(chunk, search_from)
        if start < 0:
            start = full_text.find(chunk)
        if start < 0:  # splitter altered whitespace; fall back to the running position
            start = search_from
        end = start + len(chunk)
        search_from = start + 1

        pages = [n for s, e, n in spans if s < end and e > start]
        if not pages:
            pages = [min(spans, key=lambda sp: abs(sp[0] - start))[2]]
        meta = {
            "doc_id": doc.doc_id,
            "source_file": doc.source_file,
            "page_start": pages[0],
            "page_end": pages[-1],
            "chunk_index": i,
            "ocr": any(n in ocr_pages for n in pages),
        }
        nodes.append(TextNode(
            id_=f"{doc.doc_id}-{i}",
            text=chunk,
            metadata=meta,
            # Only the file name is worth embedding; ids and counters are noise for similarity search.
            excluded_embed_metadata_keys=[k for k in meta if k != "source_file"],
            excluded_llm_metadata_keys=list(meta),
        ))
    return nodes


# ---------------------------------------------------------------- retrieval

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,'’][a-z0-9]+)*")  # keeps "1,250.00" and "lender's" whole


def keyword_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, node_id in enumerate(ranking, start=1):
            scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    node: TextNode
    score: float                        # the score the final ranking used
    dense_score: Optional[float] = None  # cosine similarity, when the chunk came from vector search
    rerank_score: Optional[float] = None  # cross-encoder probability (0-1), when re-ranking ran

    @property
    def meta(self) -> dict:
        return self.node.metadata

    @property
    def text(self) -> str:
        return self.node.get_content()

    @property
    def relevance(self) -> Optional[float]:
        return self.rerank_score if self.rerank_score is not None else self.dense_score


class KnowledgeBase:
    """One searchable collection of documents. Optionally persisted to disk."""

    def __init__(self, persist_dir: str = "") -> None:
        init_models()
        self.persist_dir = persist_dir
        self._lock = threading.RLock()
        self._index: Optional[VectorStoreIndex] = None
        self._nodes: dict[str, TextNode] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[str] = []

        if persist_dir and os.path.exists(os.path.join(persist_dir, "docstore.json")):
            storage = StorageContext.from_defaults(persist_dir=persist_dir)
            self._index = load_index_from_storage(storage)
            self._nodes = dict(self._index.docstore.docs.items())
            self._rebuild_keyword_index()
            log.info("Loaded %d chunks from %s", len(self._nodes), persist_dir)

    # ----- contents

    @property
    def is_empty(self) -> bool:
        return not self._nodes

    def documents(self) -> dict[str, str]:
        """doc_id -> file name."""
        return {n.metadata["doc_id"]: n.metadata["source_file"] for n in self._nodes.values()}

    def source_files(self) -> list[str]:
        return sorted(set(self.documents().values()))

    def add(self, docs: list[ParsedDocument]) -> tuple[list[ParsedDocument], int, list[str]]:
        """Index new documents incrementally. Returns (added_docs, chunks_added, duplicate_file_names)."""
        with self._lock:
            known = self.documents()
            added, duplicates, new_nodes = [], [], []
            for doc in docs:
                if doc.doc_id in known:
                    duplicates.append(doc.source_file)
                    continue
                known[doc.doc_id] = doc.source_file
                added.append(doc)
                new_nodes.extend(chunk_document(doc))

            if new_nodes:
                if self._index is None:
                    self._index = VectorStoreIndex(new_nodes)
                else:
                    self._index.insert_nodes(new_nodes)
                self._nodes.update({n.node_id: n for n in new_nodes})
                self._rebuild_keyword_index()
                if self.persist_dir:
                    self._index.storage_context.persist(persist_dir=self.persist_dir)
            return added, len(new_nodes), duplicates

    def _rebuild_keyword_index(self) -> None:
        self._bm25_ids = list(self._nodes)
        corpus = [keyword_tokens(self._nodes[i].get_content()) for i in self._bm25_ids]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    # ----- search

    def _keyword_search(self, query: str, limit: int, keep: Callable[[TextNode], bool]) -> list[str]:
        tokens = keyword_tokens(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        results = []
        for i in np.argsort(-scores):
            if scores[i] <= 0:
                break
            node_id = self._bm25_ids[i]
            if keep(self._nodes[node_id]):
                results.append(node_id)
                if len(results) >= limit:
                    break
        return results

    def retrieve(
        self,
        query: str,
        top_k: int,
        files: Optional[list[str]] = None,
        mode: str = "hybrid_rerank",
    ) -> list[Hit]:
        """Return the top_k chunks for `query`, optionally restricted to some source files.

        dense         - vector similarity only (the original pipeline)
        hybrid        - vector + BM25 keyword search, merged with reciprocal-rank fusion
        hybrid_rerank - hybrid candidates re-scored by a cross-encoder (falls back to hybrid if disabled)
        """
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}")
        with self._lock:
            if self._index is None:
                return []
            allowed = set(files) if files else None

            def keep(node: TextNode) -> bool:
                return allowed is None or node.metadata.get("source_file") in allowed

            # With a file filter, score every chunk (cheap at this scale) so the filter can't starve results.
            pool = len(self._nodes) if allowed else max(CONFIG.candidate_pool, top_k)

            dense = [
                (r.node.node_id, r.score)
                for r in self._index.as_retriever(similarity_top_k=pool).retrieve(query)
                if keep(r.node)
            ]
            dense_scores = dict(dense)
            if mode == "dense":
                return [
                    Hit(self._nodes[nid], score or 0.0, dense_score=score)
                    for nid, score in dense[:top_k]
                ]

            keyword = self._keyword_search(query, pool, keep)
            fused = _reciprocal_rank_fusion([[nid for nid, _ in dense], keyword])
            if mode == "hybrid" or _reranker is None:
                return [
                    Hit(self._nodes[nid], score, dense_score=dense_scores.get(nid))
                    for nid, score in fused[:top_k]
                ]

            candidates = [self._nodes[nid] for nid, _ in fused[: max(CONFIG.candidate_pool, top_k)]]
            scores = np.asarray(
                _reranker.predict([(query, n.get_content()) for n in candidates]), dtype=float
            )
            if scores.min() < 0 or scores.max() > 1:  # raw logits on some library versions -> probabilities
                scores = 1.0 / (1.0 + np.exp(-scores))
            order = np.argsort(-scores)[:top_k]
            return [
                Hit(
                    candidates[i],
                    float(scores[i]),
                    dense_score=dense_scores.get(candidates[i].node_id),
                    rerank_score=float(scores[i]),
                )
                for i in order
            ]
