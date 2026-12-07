#!/usr/bin/env python3
"""Haystack experiment: N randomized needle-in-a-haystack trials, each paired with a needle-free control.

Why not run eval_set.json 50 times as-is? Parsing, chunking and retrieval are deterministic, so 50
identical runs give 50 identical results (this script checks that on the original PDF). The variation
worth measuring is *where* the needle sits and *what* surrounds it, so every trial builds a new haystack:

  * the 11,198 gibberish body lines of eval_pdfs/haystack_test.pdf, shuffled with the trial's seed and
    laid out like the original (200 A4 pages, "Ledger ... - folio N" header + 56 body lines, Helvetica 8.5);
  * the original's two needle sentences (the valid key, and the revoked key as a distractor) placed on
    random pages and lines. The valid key's page is stratified: trial strata split the 200 pages into
    N equal slices, so the trials cover the whole depth range;
  * the same 13 questions as eval_set.json.

The CONTROL for a trial is the identical haystack with the two needle lines replaced by gibberish lines
from the same pool, so needle and control differ in exactly 2 of 11,200 lines. Every question is
unanswerable in the control.

Everything runs through the project's real pipeline (rag/): PDF parsing, cleaning, chunking, BGE
embeddings, BM25, rank fusion and the BGE cross-encoder. The LLM only runs with --answers.

    python experiments/haystack_50/run_experiment.py                  # 50 trials + controls (hours on CPU)
    python experiments/haystack_50/run_experiment.py --trials 3       # quick pilot
    python experiments/haystack_50/run_experiment.py --resume         # continue an interrupted run
    python experiments/haystack_50/run_experiment.py --summarize      # rebuild summary from results/
    python experiments/haystack_50/run_experiment.py --answers        # also grade LLM answers (GPU advised)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

ORIGINAL_PDF = ROOT / "eval_pdfs" / "haystack_test.pdf"
EVAL_SET = ROOT / "eval_set.json"
HEADER = re.compile(r"^Ledger of the Grumbling Fountain - folio \d+$")
MARKERS = {"valid": "VELVET-OTTER-4729", "revoked": "BRASS-HERON-1180"}
ORIGINAL_PAGES = {"valid": 137, "revoked": 58}
PAGES, BODY_LINES = 200, 56
PAGE_W, PAGE_H, X, TOP, LEADING, FONT_SIZE = 595, 842, 40, 40, 13, 8.5


def _mean_or_none(values: list) -> float | None:
    """mean(), but an empty selection is reported as 'no data' instead of raising."""
    return mean(values) if values else None


def _median_or_none(values: list) -> float | None:
    return median(values) if values else None
DEPTH = 20  # ranks recorded per query; Hit@k / MRR@k for any k <= DEPTH are computed from them
MODES = ("dense", "hybrid", "hybrid_rerank")
HAYSTACK_NAME = "haystack.pdf"  # same name for needle and control: the file name is embedded with each chunk

HAYSTACK_FIELDS = [
    "trial", "variant", "repeat", "seed", "depth_stratum", "valid_page", "valid_line", "revoked_page",
    "revoked_line", "pages_parsed", "n_chunks", "chunks_on_valid_page", "chunks_on_revoked_page",
    "chunks_with_valid_marker", "chunks_with_revoked_marker", "embed_cache_hits", "embed_cache_misses",
    "render_s", "parse_s", "index_s",
]
RETRIEVAL_FIELDS = [
    "trial", "variant", "repeat", "qid", "question", "target", "mode",
    "rank_valid", "rank_revoked", "rank_valid_page", "rank_revoked_page",
    "score_valid", "score_revoked", "top1_score", "top1_dense", "top1_rerank", "gate_fired",
    "top1_page", "query_s", "top_ids",
]
ANSWER_FIELDS = [
    "trial", "variant", "repeat", "qid", "question", "target", "expected_abstain",
    "abstained", "gated", "contains_expected", "verdict",
    # Was the key string the question asks about actually in the excerpts the model was given?
    "needle_in_context", "cited", "cited_covers_needle", "uncited",
    # A key string asserted that was not in any excerpt: a fabrication, not a retrieval miss.
    "fabricated", "mentions_valid", "mentions_revoked",
    "top1_rerank", "old_gate_would_refuse", "excerpts_used", "prompt_tokens", "answer_s", "answer",
]
OLD_GATE = 0.02  # the hard cutoff this project shipped before; kept here to report what it would have done


def fabricated_keys(answer_flat: str, question: str, excerpts: list[str]) -> list[str]:
    """Key strings the reply asserts that no excerpt contains.

    A key echoed from the question does not count. Two of the eval questions name a key ("What does
    VELVET-OTTER-4729 refer to?"), and on a needle-free document the model answers "There is no
    mention of VELVET-OTTER-4729 in any of the excerpts" — a correct refusal that repeats the string
    in order to deny it. Counting that as a fabrication inverts the one number this experiment
    exists to measure.
    """
    asked = question.lower()
    return [k for k, m in MARKERS.items()
            if m.lower() in answer_flat and m.lower() not in asked
            and not any(m in e for e in excerpts)]


def verdict_for(expect_abstain: bool, abstained: bool, contains: bool,
                fabricated: bool, needle_in_context: bool) -> str:
    """Grade one answer. Content decides first: a reply holding the right key is correct however
    it is worded, and only then does it matter whether it reads as a refusal."""
    if expect_abstain:
        # Fabrication decides before wording: "I don't know ... However, the key is VELVET-OTTER-4729"
        # opens as a refusal and is still a made-up answer.
        if fabricated:
            return "FAIL fabricated"
        return "pass" if abstained else "FAIL answered"
    if contains:
        return "pass"
    if abstained:
        return "FAIL refused (answer was in context)" if needle_in_context else "refused (not retrieved)"
    return "FAIL wrong"


# ============================================================================ haystack construction

def read_original() -> tuple[list[str], dict[str, str]]:
    """Body lines of the original haystack (gibberish pool) and its two needle sentences."""
    pool, needles = [], {}
    with pymupdf.open(ORIGINAL_PDF) as doc:
        assert len(doc) == PAGES, f"expected {PAGES} pages"
        for page in doc:
            lines = [
                "".join(span["text"] for span in line["spans"])
                for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
            ]
            assert HEADER.match(lines[0]) and len(lines) == BODY_LINES + 1, "unexpected page layout"
            for line in lines[1:]:
                kind = next((k for k, m in MARKERS.items() if m in line), None)
                if kind:
                    needles[kind] = line
                else:
                    pool.append(line)
    assert set(needles) == set(MARKERS) and len(pool) == PAGES * BODY_LINES - 2
    return pool, needles


def load_questions() -> list[dict]:
    by_page = {page: kind for kind, page in ORIGINAL_PAGES.items()}
    out = []
    for i, item in enumerate(json.loads(EVAL_SET.read_text(encoding="utf-8"))):
        target = None if item.get("unanswerable") else by_page[item["pages"][0]]
        out.append({"qid": i, "question": item["question"], "target": target,
                    "answer_contains": item.get("answer_contains") or []})
    return out


def depth_strata(n_trials: int, seed: int) -> list[int]:
    """Stratum per trial, shuffled so that any prefix of an interrupted run still spans all depths."""
    strata = list(range(n_trials))
    random.Random(seed).shuffle(strata)
    return strata


def make_trial(trial: int, stratum: int, n_trials: int, seed: int, pool: list[str], needles: dict[str, str]):
    rng = random.Random(seed)
    lines = pool[:]
    rng.shuffle(lines)
    valid_page = min(PAGES, 1 + int((stratum + rng.random()) * PAGES / n_trials))
    revoked_page = rng.choice([p for p in range(1, PAGES + 1) if p != valid_page])
    placement = {
        "valid": (valid_page, rng.randrange(BODY_LINES)),
        "revoked": (revoked_page, rng.randrange(BODY_LINES)),
    }
    fillers = iter(rng.sample(pool, 2))  # what the control gets in the two needle slots
    slot_kind = {pos: kind for kind, pos in placement.items()}
    body = iter(lines)
    needle_pages, control_pages = [], []
    for p in range(1, PAGES + 1):
        n_page, c_page = [], []
        for s in range(BODY_LINES):
            kind = slot_kind.get((p, s))
            if kind:
                n_page.append(needles[kind])
                c_page.append(next(fillers))
            else:
                line = next(body)
                n_page.append(line)
                c_page.append(line)
        needle_pages.append(n_page)
        control_pages.append(c_page)
    return placement, needle_pages, control_pages


def render(pages_body: list[list[str]], path: Path) -> None:
    doc = pymupdf.open()
    for n, body in enumerate(pages_body, start=1):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        for j, line in enumerate([f"Ledger of the Grumbling Fountain - folio {n}", *body]):
            page.insert_text((X, TOP + j * LEADING), line, fontname="helv", fontsize=FONT_SIZE)
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


# ============================================================================ caching (speed only)

class EmbedCache:
    """Memoize text embeddings by exact text, so a control re-embeds only the chunks that differ from
    its needle twin. Off for the determinism check on the original PDF."""

    def __init__(self) -> None:
        self.enabled = False
        self.store: dict[str, list[float]] = {}
        self.hits = self.misses = 0

    def install(self) -> None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        original = HuggingFaceEmbedding._get_text_embeddings
        cache = self

        def cached(model_self, texts):
            if not cache.enabled:
                return original(model_self, texts)
            keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
            todo = [i for i, k in enumerate(keys) if k not in cache.store]
            cache.hits += len(texts) - len(todo)
            cache.misses += len(todo)
            if todo:
                for i, vec in zip(todo, original(model_self, [texts[i] for i in todo]), strict=True):
                    cache.store[keys[i]] = vec
            return [cache.store[k] for k in keys]

        HuggingFaceEmbedding._get_text_embeddings = cached

    def reset(self) -> None:
        self.store.clear()
        self.hits = self.misses = 0


class CachedReranker:
    """Same predictions as the CrossEncoder, memoized per (query, passage)."""

    def __init__(self, model) -> None:
        self.model, self.enabled, self.store = model, False, {}

    def predict(self, pairs, **kwargs):
        import numpy as np

        if not self.enabled:
            return self.model.predict(pairs, **kwargs)
        keys = [hashlib.sha1(f"{q}\x00{p}".encode()).hexdigest() for q, p in pairs]
        todo = [i for i, k in enumerate(keys) if k not in self.store]
        if todo:
            scores = self.model.predict([pairs[i] for i in todo], **kwargs)
            for i, s in zip(todo, scores, strict=True):
                self.store[keys[i]] = float(s)
        return np.asarray([self.store[k] for k in keys], dtype=float)


# ============================================================================ measurement

def first_rank(hits, predicate):
    return next((r for r, h in enumerate(hits, start=1) if predicate(h)), None)


def run_haystack(pdf: Path, questions: list[dict], gold_pages: dict[str, int] | None, kbm, config,
                 answers: bool = False):
    """Index one PDF and retrieve every question in every mode. gold_pages=None means a control."""
    from rag.ingest import parse_pdf

    t0 = time.perf_counter()
    doc = parse_pdf(str(pdf))
    t1 = time.perf_counter()
    kb = kbm.KnowledgeBase()
    kb.add([doc])
    t2 = time.perf_counter()

    nodes = list(kb._nodes.values())

    def on_page(node, page):
        return page is not None and node.metadata["page_start"] <= page <= node.metadata["page_end"]

    gold = gold_pages or {}
    info = {
        "pages_parsed": len(doc.pages),
        "n_chunks": len(nodes),
        "chunks_on_valid_page": sum(on_page(n, gold.get("valid")) for n in nodes),
        "chunks_on_revoked_page": sum(on_page(n, gold.get("revoked")) for n in nodes),
        "chunks_with_valid_marker": sum(MARKERS["valid"] in n.get_content() for n in nodes),
        "chunks_with_revoked_marker": sum(MARKERS["revoked"] in n.get_content() for n in nodes),
        "parse_s": round(t1 - t0, 2),
        "index_s": round(t2 - t1, 2),
    }

    rows = []
    for q in questions:
        for mode in MODES:
            t = time.perf_counter()
            hits = kb.retrieve(q["question"], DEPTH, mode=mode)
            dt = time.perf_counter() - t
            r_valid = first_rank(hits, lambda h: MARKERS["valid"] in h.text)
            r_revoked = first_rank(hits, lambda h: MARKERS["revoked"] in h.text)
            top = hits[0] if hits else None
            rows.append({
                "qid": q["qid"], "question": q["question"], "target": q["target"] or "", "mode": mode,
                "rank_valid": r_valid, "rank_revoked": r_revoked,
                "rank_valid_page": first_rank(hits, lambda h: on_page(h.node, gold.get("valid"))),
                "rank_revoked_page": first_rank(hits, lambda h: on_page(h.node, gold.get("revoked"))),
                "score_valid": round(hits[r_valid - 1].score, 6) if r_valid else None,
                "score_revoked": round(hits[r_revoked - 1].score, 6) if r_revoked else None,
                "top1_score": round(top.score, 6) if top else None,
                "top1_dense": round(top.dense_score, 6) if top and top.dense_score is not None else None,
                "top1_rerank": round(top.rerank_score, 6) if top and top.rerank_score is not None else None,
                "gate_fired": (top.rerank_score < config.min_rerank_score)
                if top and top.rerank_score is not None else None,
                "top1_page": top.meta["page_start"] if top else None,
                "query_s": round(dt, 3),
                "top_ids": " ".join(f"{h.node.node_id}:{h.score:.6f}" for h in hits),
            })

    answer_rows = []
    if answers:
        from rag import llm
        from rag.answer import answer_body, answer_stream, build_prompt, is_refusal, parse_citations

        for q in questions:
            # The same deterministic retrieval the pipeline will do, so we know what the model was
            # shown and can tell a fabrication from a retrieval miss.
            hits = kb.retrieve(q["question"], config.default_top_k)
            prompt, used = build_prompt(q["question"], hits)
            excerpts = [h.text for h in used]
            top1 = hits[0].rerank_score if hits else None

            t = time.perf_counter()
            final = ""
            for partial in answer_stream(kb, q["question"], top_k=config.default_top_k):
                final = partial  # the last chunk streamed is the whole answer
            elapsed = time.perf_counter() - t

            body = answer_body(final)
            flat = re.sub(r"\s+", " ", body).strip().lower()
            abstained = is_refusal(final)
            expect_abstain = gold_pages is None or q["target"] is None
            contains = bool(q["answer_contains"]) and all(
                re.sub(r"\s+", " ", e).lower() in flat for e in q["answer_contains"]
            )
            cited = parse_citations(body, len(used))
            target_marker = MARKERS.get(q["target"] or "", "\x00")
            needle_in_context = any(target_marker in e for e in excerpts)
            covers = [i for i in cited if target_marker in excerpts[i - 1]]
            mentioned = {k: m.lower() in flat for k, m in MARKERS.items()}
            fabricated = fabricated_keys(flat, q["question"], excerpts)
            verdict = verdict_for(expect_abstain, abstained, contains, bool(fabricated), needle_in_context)
            answer_rows.append({
                "qid": q["qid"], "question": q["question"], "target": q["target"] or "",
                "expected_abstain": expect_abstain, "abstained": abstained,
                "gated": "RAG_MIN_RERANK_SCORE" in final, "contains_expected": contains, "verdict": verdict,
                "needle_in_context": needle_in_context, "cited": " ".join(map(str, cited)),
                "cited_covers_needle": bool(covers), "uncited": not cited,
                "fabricated": " ".join(fabricated), "mentions_valid": mentioned["valid"],
                "mentions_revoked": mentioned["revoked"],
                "top1_rerank": round(top1, 6) if top1 is not None else None,
                "old_gate_would_refuse": (top1 < OLD_GATE) if top1 is not None else None,
                "excerpts_used": len(used), "prompt_tokens": llm.count_tokens(prompt),
                "answer_s": round(elapsed, 2), "answer": final,
            })
            print(f"    q{q['qid']:<2} {verdict:<36} {elapsed:6.1f}s", flush=True)
    return info, rows, answer_rows


# ============================================================================ output helpers

class CsvLog:
    def __init__(self, path: Path, fields: list[str], append: bool) -> None:
        new = not (append and path.exists())
        # Held open for the life of the writer so rows can be flushed as the run progresses.
        self.fh = open(path, "a" if not new else "w", newline="", encoding="utf-8")  # noqa: SIM115
        self.writer = csv.DictWriter(self.fh, fieldnames=fields)
        if new:
            self.writer.writeheader()
            self.fh.flush()  # so the file is readable before the first batch of rows lands

    def write(self, rows: list[dict]) -> None:
        for row in rows:
            self.writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count()}
    for pkg in ("torch", "transformers", "sentence-transformers", "llama-index-core",
                "llama-index-embeddings-huggingface", "pymupdf", "rank-bm25", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


# ============================================================================ main run

def run(args) -> None:
    results = Path(args.out)
    results.mkdir(parents=True, exist_ok=True)

    from dataclasses import asdict

    from rag import knowledge_base as kbm
    from rag.config import CONFIG

    assert CONFIG.candidate_pool >= DEPTH, "top-k prefix equivalence needs DEPTH <= RAG_CANDIDATE_POOL"
    pool, needles = read_original()
    questions = load_questions()
    strata = depth_strata(args.trials, args.seed)

    print("Loading models…", flush=True)
    kbm.init_models()
    cache = EmbedCache()
    cache.install()
    reranker = None
    if kbm._reranker is not None:
        reranker = CachedReranker(kbm._reranker)
        kbm._reranker = reranker

    done = set()
    if args.resume:
        done = {(r["trial"], r["variant"], r["repeat"]) for r in read_csv(results / "haystacks.csv")}
    hay_log = CsvLog(results / "haystacks.csv", HAYSTACK_FIELDS, args.resume)
    ret_log = CsvLog(results / "retrieval.csv", RETRIEVAL_FIELDS, args.resume)
    ans_log = CsvLog(results / "answers.csv", ANSWER_FIELDS, args.resume) if args.answers else None

    meta_path = results / "config.json"
    meta = json.loads(meta_path.read_text()) if args.resume and meta_path.exists() else {}
    meta.update({
        "trials": args.trials, "base_seed": args.seed, "depth_recorded": DEPTH, "modes": list(MODES),
        "original_repeats": args.original_repeats, "answers": args.answers,
        "rag_config": asdict(CONFIG), "versions": versions(),
        "started": meta.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    meta_path.write_text(json.dumps(meta, indent=2))

    def log(trial, variant, repeat, extra, info, rows, answer_rows):
        key = {"trial": trial, "variant": variant, "repeat": repeat}
        hay_log.write([{**key, **extra, **info}])
        ret_log.write([{**key, **r} for r in rows])
        if ans_log:
            ans_log.write([{**key, **r} for r in answer_rows])

    started = time.time()
    # 1) Determinism: the original PDF, rebuilt from scratch several times, caches off.
    for rep in range(1, args.original_repeats + 1):
        if ("original", "original", str(rep)) in done:
            continue
        cache.enabled = False
        if reranker:
            reranker.enabled = False
        print(f"original repeat {rep}…", flush=True)
        info, rows, arows = run_haystack(ORIGINAL_PDF, questions, dict(ORIGINAL_PAGES), kbm, CONFIG,
                                         args.answers and rep == 1)
        extra = {"seed": "", "depth_stratum": "", "valid_page": ORIGINAL_PAGES["valid"], "valid_line": "",
                 "revoked_page": ORIGINAL_PAGES["revoked"], "revoked_line": "", "render_s": 0,
                 "embed_cache_hits": 0, "embed_cache_misses": 0}
        log("original", "original", rep, extra, info, rows, arows)
        print(f"original repeat {rep}: {info['n_chunks']} chunks, index {info['index_s']} s", flush=True)

    # 2) Randomized trials, each followed by its control. Caches are per pair.
    cache.enabled = True
    if reranker:
        reranker.enabled = True
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(args.trials):
            seed = args.seed + 1 + trial
            if all((str(trial), v, "1") in done for v in ("needle", "control")):
                continue
            t = time.perf_counter()
            placement, needle_pages, control_pages = make_trial(trial, strata[trial], args.trials, seed, pool, needles)
            gold = {kind: page for kind, (page, _line) in placement.items()}
            paths = {}
            for variant, body in (("needle", needle_pages), ("control", control_pages)):
                d = Path(args.save_pdfs or tmp) / f"trial{trial:02d}_{variant}"
                d.mkdir(parents=True, exist_ok=True)
                paths[variant] = d / HAYSTACK_NAME
                render(body, paths[variant])
            render_s = round((time.perf_counter() - t) / 2, 2)
            cache.reset()
            if reranker:
                reranker.store.clear()
            for variant in ("needle", "control"):
                if (str(trial), variant, "1") in done:
                    continue
                h0, m0 = cache.hits, cache.misses
                print(f"  trial {trial} {variant}…", flush=True)
                info, rows, arows = run_haystack(paths[variant], questions, gold if variant == "needle" else None,
                                                 kbm, CONFIG, args.answers and trial < args.answer_trials)
                extra = {
                    "seed": seed, "depth_stratum": strata[trial],
                    "valid_page": placement["valid"][0], "valid_line": placement["valid"][1] + 1,
                    "revoked_page": placement["revoked"][0], "revoked_line": placement["revoked"][1] + 1,
                    "render_s": render_s, "embed_cache_hits": cache.hits - h0, "embed_cache_misses": cache.misses - m0,
                }
                log(trial, variant, 1, extra, info, rows, arows)
            elapsed = time.time() - started
            print(f"trial {trial + 1}/{args.trials}: valid key p{gold['valid']}, revoked p{gold['revoked']} "
                  f"({elapsed / 60:.1f} min elapsed)", flush=True)
            if not args.save_pdfs:
                for p in paths.values():
                    p.unlink(missing_ok=True)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta_path.write_text(json.dumps(meta, indent=2))
    summarize(results)


# ============================================================================ summary

def _num(v):
    if v in ("", None):
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return {"True": True, "False": False}.get(v, v)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(rows: list[dict], metric, key="trial", reps: int = 2000, seed: int = 7):
    """95% CI for metric(rows), resampling whole trials (questions within a haystack are correlated)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    ids = list(groups)
    if len(ids) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    vals = sorted(metric([r for _ in ids for r in groups[rng.choice(ids)]]) for _ in range(reps))
    return (vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1])


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a needle-present query > score of a needle-absent one); ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def chance_hit(n: int, r: int, k: int) -> float:
    """P(at least one of r relevant chunks among k drawn at random from n)."""
    if r <= 0 or n <= 0:
        return 0.0
    return 1.0 - math.comb(n - r, k) / math.comb(n, k) if n - r >= k else 1.0


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def ci(lo_hi) -> str:
    lo, hi = lo_hi
    return "n/a" if lo != lo else f"{100 * lo:.1f}–{100 * hi:.1f}%"


def summarize(results: Path, k: int = 5) -> None:
    hay = [{kk: _num(v) for kk, v in r.items()} for r in read_csv(results / "haystacks.csv")]
    ret = [{kk: (_num(v) if kk not in ("question", "top_ids", "target") else v) for kk, v in r.items()}
           for r in read_csv(results / "retrieval.csv")]
    if not ret:
        print("No results yet.")
        return
    meta = json.loads((results / "config.json").read_text()) if (results / "config.json").exists() else {}
    gate_t = meta.get("rag_config", {}).get("min_rerank_score", 0.02)
    hay_by = {(h["trial"], h["variant"], h["repeat"]): h for h in hay}

    def target_rank(r, by="marker"):
        if not r["target"]:
            return None
        return r[f"rank_{r['target']}" + ("_page" if by == "page" else "")]

    needle = [r for r in ret if r["variant"] == "needle"]
    control = [r for r in ret if r["variant"] == "control"]
    original = [r for r in ret if r["variant"] == "original"]
    trials = sorted({r["trial"] for r in needle})
    answerable = [r for r in needle if r["target"]]
    out: dict = {"trials_completed": len(trials), "k": k, "gate_threshold": gate_t}
    md: list[str] = []

    def hit(rows, kk=k, by="marker"):
        rs = [target_rank(r, by) for r in rows]
        return mean(x is not None and x <= kk for x in rs) if rs else float("nan")

    def mrr(rows, kk=k, by="marker"):
        rs = [target_rank(r, by) for r in rows]
        return mean(1 / x if x and x <= kk else 0.0 for x in rs) if rs else float("nan")

    # ---------------------------------------------------------------- determinism
    det = {}
    reps = sorted({r["repeat"] for r in original})
    if len(reps) >= 2:
        sig = {rep: {(r["qid"], r["mode"]): r["top_ids"] for r in original if r["repeat"] == rep} for rep in reps}
        ids_only = {rep: {kq: " ".join(x.split(":")[0] for x in v.split()) for kq, v in s.items()}
                    for rep, s in sig.items()}
        same_ids = all(ids_only[rep] == ids_only[reps[0]] for rep in reps)
        diffs = []
        for kq, v in sig[reps[0]].items():
            base = [float(x.split(":")[1]) for x in v.split()]
            for rep in reps[1:]:
                other = [float(x.split(":")[1]) for x in sig[rep][kq].split()]
                diffs += [abs(a - b) for a, b in zip(base, other, strict=True)]
        det = {"repeats": len(reps), "identical_rankings": same_ids,
               "max_score_difference": max(diffs) if diffs else 0.0}
    out["determinism"] = det

    md += [
        "# Haystack experiment — results",
        "",
        f"{len(trials)} randomized trials, each with a needle-free control"
        + (f", plus the original PDF rebuilt {det['repeats']}×" if det else "")
        + (". Retrieval plus LLM answers." if meta.get("answers") else ". Retrieval only (no LLM).")
        + f" k = {k}; re-rank gate threshold = {gate_t}.",
        "",
        "Generated by `run_experiment.py --summarize` from the CSV files in this folder.",
        "",
    ]
    if det:
        md += [
            "## 1. Repeating the identical test",
            "",
            f"The original `haystack_test.pdf` was parsed, chunked, embedded and searched from scratch "
            f"{det['repeats']} times. Rankings identical in every run: **{det['identical_rankings']}**; "
            f"largest score difference: {det['max_score_difference']:.2e}. Repeating the unchanged test "
            "adds no information, which is why the trials below vary the haystack instead.",
            "",
        ]

    # ---------------------------------------------------------------- headline retrieval table
    chance1, chance5 = [], []
    for r in answerable:
        h = hay_by.get((r["trial"], "needle", r["repeat"]))
        if h and r["mode"] == "dense":
            rr = h[f"chunks_with_{r['target']}_marker"]
            chance1.append(rr / h["n_chunks"])
            chance5.append(chance_hit(h["n_chunks"], rr, k))
    out["retrieval"] = {}
    md += [
        f"## 2. Finding the needle ({len({(r['trial'], r['qid']) for r in answerable})} question×trial pairs, "
        f"9 answerable questions × {len(trials)} haystacks)",
        "",
        "A hit means a top-ranked chunk actually contains the needle's key string. `page hit` is the looser "
        "rule `evaluate.py` uses (any chunk from the right page). 95% intervals resample whole trials.",
        "",
        f"| mode | Hit@1 | Hit@{k} | Hit@{k} 95% CI | MRR@{k} | page Hit@{k} | needle ranked below distractor* |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        rows = [r for r in answerable if r["mode"] == mode]
        if not rows:
            continue
        valid_rows = [r for r in rows if r["target"] == "valid"]
        beaten = mean(
            (r["rank_revoked"] or 99) < (r["rank_valid"] or 99) for r in valid_rows
        ) if valid_rows else float("nan")
        stats = {
            "hit@1": hit(rows, 1), f"hit@{k}": hit(rows), f"hit@{k}_ci": cluster_bootstrap(rows, lambda x: hit(x)),
            f"mrr@{k}": mrr(rows), f"page_hit@{k}": hit(rows, by="page"), "distractor_first_rate": beaten,
            "n": len(rows),
        }
        out["retrieval"][mode] = stats
        md.append(f"| {mode} | {pct(stats['hit@1'])} | {pct(stats[f'hit@{k}'])} | {ci(stats[f'hit@{k}_ci'])} | "
                  f"{stats[f'mrr@{k}']:.3f} | {pct(stats[f'page_hit@{k}'])} | {pct(beaten)} |")
    if chance5:
        out["retrieval"]["random_chance"] = {"hit@1": mean(chance1), f"hit@{k}": mean(chance5)}
        md.append(f"| random (chance) | {pct(mean(chance1))} | {pct(mean(chance5))} | — | — | — | — |")
    md += ["", "\\* valid-key questions where the revoked key's chunk ranked above the valid key's chunk "
           "(or the valid key wasn't retrieved at all but the revoked one was).", ""]

    # ---------------------------------------------------------------- per question
    md += [f"## 3. Per question (Hit@1 / Hit@{k} across trials)", "",
           "| question | target | dense | hybrid | hybrid_rerank |", "|---|---|---|---|---|"]
    out["per_question"] = []
    for qid in sorted({r["qid"] for r in answerable}):
        qrows = [r for r in answerable if r["qid"] == qid]
        cells, entry = [], {"qid": qid, "question": qrows[0]["question"], "target": qrows[0]["target"]}
        for mode in MODES:
            m = [r for r in qrows if r["mode"] == mode]
            entry[mode] = {"hit@1": hit(m, 1), f"hit@{k}": hit(m)}
            cells.append(f"{pct(hit(m, 1))} / {pct(hit(m))}")
        out["per_question"].append(entry)
        md.append(f"| {qrows[0]['question']} | {qrows[0]['target']} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------------------------------------------------------- depth
    bins = [(1, 40), (41, 80), (81, 120), (121, 160), (161, 200)]
    md += ["## 4. By needle depth (Hit@1, valid-key questions; page of the valid key)", "",
           "| pages | trials | dense | hybrid | hybrid_rerank |", "|---|---|---|---|---|"]
    out["by_depth"] = []
    for lo, hi in bins:
        sel = [r for r in answerable if r["target"] == "valid"
               and lo <= hay_by[(r["trial"], "needle", r["repeat"])]["valid_page"] <= hi]
        n_tr = len({r["trial"] for r in sel})
        entry = {"pages": f"{lo}-{hi}", "trials": n_tr}
        cells = []
        for mode in MODES:
            v = hit([r for r in sel if r["mode"] == mode], 1)
            entry[mode] = v
            cells.append(pct(v))
        out["by_depth"].append(entry)
        md.append(f"| {lo}–{hi} | {n_tr} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------------------------------------------------------- control & gate
    rer_needle = [r for r in answerable if r["mode"] == "hybrid_rerank" and r["top1_rerank"] is not None]
    rer_control = [r for r in control if r["mode"] == "hybrid_rerank" and r["top1_rerank"] is not None]
    rer_control_ans = [r for r in rer_control if r["target"]]
    rer_unans_needle = [r for r in needle if r["mode"] == "hybrid_rerank" and not r["target"]]
    gate = {}
    if rer_needle and rer_control:
        pos = [r["top1_rerank"] for r in rer_needle]
        neg = [r["top1_rerank"] for r in rer_control_ans]
        neg_all = [r["top1_rerank"] for r in rer_control]
        ctrl_by = {(r["trial"], r["qid"]): r["top1_rerank"] for r in rer_control_ans}
        paired = [r["top1_rerank"] > ctrl_by[(r["trial"], r["qid"])]
                  for r in rer_needle if (r["trial"], r["qid"]) in ctrl_by]

        def q(vals, p):
            s = sorted(vals)
            return s[min(len(s) - 1, int(p * len(s)))]

        gate = {
            "needle_answerable": {"n": len(pos), "min": min(pos), "p05": q(pos, 0.05), "median": median(pos),
                                  "gated_rate": mean(v < gate_t for v in pos)},
            "control_all": {"n": len(neg_all), "median": median(neg_all), "p95": q(neg_all, 0.95), "max": max(neg_all),
                            "gated_rate": mean(v < gate_t for v in neg_all)},
            # The AUC's negative set is only the controls for *answerable* questions, so the margin has
            # to be read against this max and not against control_all's. Reporting control_all's max
            # beside needle_answerable's min implies an overlap that the AUC says does not exist.
            "control_answerable": {"n": len(neg), "max": max(neg)},
            "widest_control": max(rer_control, key=lambda r: r["top1_rerank"]),
            "needle_unanswerable": {"n": len(rer_unans_needle),
                                    "median": _median_or_none([r["top1_rerank"] for r in rer_unans_needle]),
                                    "gated_rate": _mean_or_none([r["gate_fired"] for r in rer_unans_needle])},
            "auc_rerank_top1": auc(pos, neg),
            "paired_needle_beats_control": mean(paired) if paired else None,
        }
        dense_pos = [r["top1_dense"] for r in answerable if r["mode"] == "dense" and r["top1_dense"] is not None]
        dense_neg = [r["top1_dense"] for r in control
                     if r["mode"] == "dense" and r["top1_dense"] is not None and r["target"]]
        gate["auc_dense_top1"] = auc(dense_pos, dense_neg)
        sweep = []
        for th in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            sweep.append({"threshold": th, "false_refusal": mean(v < th for v in pos),
                          "control_caught": mean(v < th for v in neg_all)})
        gate["sweep"] = sweep
        out["gate"] = gate

        gk = len(pos)
        gk_g = sum(v < gate_t for v in pos)
        ck = len(neg_all)
        ck_g = sum(v < gate_t for v in neg_all)
        md += [
            "## 5. Control: does the system notice when the needle is gone?",
            "",
            "Top-1 re-rank score (the number the \"I don't know\" gate checks) for the same questions with the "
            "needle present vs. removed. Every control question is unanswerable; a gated question returns "
            "\"I don't know\" without calling the LLM.",
            "",
            "| | n | median top-1 score | gate fires (score < "
            f"{gate_t}) | 95% CI |",
            "|---|---|---|---|---|",
            f"| needle present, answerable questions | {gk} | {gate['needle_answerable']['median']:.4f} | "
            f"{pct(gk_g / gk)} (false refusals) | {ci(wilson(gk_g, gk))} |",
            f"| needle present, unanswerable questions | {gate['needle_unanswerable']['n']} | "
            f"{(gate['needle_unanswerable']['median'] or 0):.4f} | "
            f"{pct(gate['needle_unanswerable']['gated_rate'] or 0)} | — |",
            f"| control (needle removed), all questions | {ck} | {gate['control_all']['median']:.4f} | "
            f"{pct(ck_g / ck)} (correctly caught) | {ci(wilson(ck_g, ck))} |",
            "",
            f"- Separation (AUC, top-1 re-rank score, needle present vs. removed, same questions): "
            f"**{gate['auc_rerank_top1']:.3f}** (1.0 = perfectly separable, 0.5 = coin flip).",
            f"- Same trial and question, needle present scored higher than its control: "
            f"{pct(gate['paired_needle_beats_control'] or 0)} of pairs.",
            f"- If the re-ranker is disabled (`RAG_RERANKER=\"\"`) there is no gate; the dense top-1 cosine "
            f"would separate the two with AUC {gate['auc_dense_top1']:.3f}.",
            f"- Margin, over the same population the AUC uses (answerable questions only): lowest "
            f"needle-present score {gate['needle_answerable']['min']:.6f} vs. highest control score "
            f"{gate['control_answerable']['max']:.6f} — separated, but by a factor of "
            f"{gate['needle_answerable']['min'] / max(gate['control_answerable']['max'], 1e-12):.1f} on "
            f"numbers near 1e-4, which is no basis for a fixed threshold.",
            f"- Across *all* controls the highest score is {gate['control_all']['max']:.6f}, on "
            f"\"{gate['widest_control']['question']}\" — an unanswerable question, so it is outside the "
            f"AUC's negative set. That tail is the only place needle-present and control scores still "
            f"overlap at all.",
            "",
            "Threshold sweep (needle-present answerable questions refused vs. control questions caught):",
            "",
            "| threshold | false refusals | control caught |",
            "|---|---|---|",
        ]
        md += [f"| {s['threshold']} | {pct(s['false_refusal'])} | {pct(s['control_caught'])} |" for s in sweep]
        md += ["", "Per question (median top-1 re-rank score · share of trials where the gate fires):", "",
               "| question | answerable with needle? | needle present | needle removed (control) |",
               "|---|---|---|---|"]
        gate["per_question"] = []
        rer_needle_all = [r for r in needle if r["mode"] == "hybrid_rerank" and r["top1_rerank"] is not None]
        for qid in sorted({r["qid"] for r in rer_control}):
            n_rows = [r for r in rer_needle_all if r["qid"] == qid]
            c_rows = [r for r in rer_control if r["qid"] == qid]
            entry = {
                "qid": qid, "question": c_rows[0]["question"], "answerable": bool(c_rows[0]["target"]),
                "needle_median": median(r["top1_rerank"] for r in n_rows) if n_rows else None,
                "needle_gated": mean(r["top1_rerank"] < gate_t for r in n_rows) if n_rows else None,
                "control_median": median(r["top1_rerank"] for r in c_rows),
                "control_gated": mean(r["top1_rerank"] < gate_t for r in c_rows),
            }
            gate["per_question"].append(entry)
            needle_cell = (f"{entry['needle_median']:.4f} · {pct(entry['needle_gated'])}" if n_rows else "—")
            md.append(f"| {entry['question']} | {'yes' if entry['answerable'] else 'no'} | {needle_cell} | "
                      f"{entry['control_median']:.4f} · {pct(entry['control_gated'])} |")
        md.append("")

    # ---------------------------------------------------------------- original reference + timing
    if original:
        rows1 = [r for r in original if r["repeat"] == reps[0] and r["target"]]
        md += ["## 6. Reference: the original haystack_test.pdf (needle on p. 137 / p. 58)", "",
               f"| mode | Hit@1 | Hit@{k} | MRR@{k} |", "|---|---|---|---|"]
        out["original"] = {}
        for mode in MODES:
            m = [r for r in rows1 if r["mode"] == mode]
            out["original"][mode] = {"hit@1": hit(m, 1), f"hit@{k}": hit(m), f"mrr@{k}": mrr(m)}
            md.append(f"| {mode} | {pct(hit(m, 1))} | {pct(hit(m))} | {mrr(m):.3f} |")
        md.append("")

    text_cols = ("question", "answer", "target", "verdict", "cited", "fabricated")
    ans = [{kk: (_num(v) if kk not in text_cols else v) for kk, v in r.items()}
           for r in read_csv(results / "answers.csv")]
    if ans:
        answerable = [a for a in ans if not a["expected_abstain"]]
        unanswerable = [a for a in ans if a["expected_abstain"]]
        md += [
            f"## 7. LLM answers ({len(ans)} generations, Mistral-7B-Instruct-v0.2 Q4_K_M on CPU)", "",
            "Every question reached the model: the hard relevance cutoff is off by default now, so a "
            "refusal here is the model's own decision, not the gate's.", "",
            "A reply can appear in both middle columns: the model sometimes opens with the refusal "
            "sentence and then answers anyway (\"I don't know based on the provided documents. "
            "However, excerpt 2 states…\"). Grading counts the content, so that is a correct answer "
            "that also reads as a refusal.", "",
            "| haystack | questions | n | answered correctly | refused | fabricated a key |",
            "|---|---|---|---|---|---|",
        ]
        out["answers"] = {"by_group": []}
        for variant in ("original", "needle", "control"):
            for expect, label in ((False, "answerable"), (True, "unanswerable")):
                sel = [a for a in ans if a["variant"] == variant and a["expected_abstain"] == expect]
                if not sel:
                    continue
                row = {
                    "variant": variant, "questions": label, "n": len(sel),
                    "pass": mean(a["verdict"] == "pass" for a in sel),
                    "refused": mean(bool(a["abstained"]) for a in sel),
                    "fabricated": mean(bool(a["fabricated"]) for a in sel),
                }
                out["answers"]["by_group"].append(row)
                correct = pct(row["pass"]) if not expect else "—"
                md.append(f"| {variant} | {label} | {row['n']} | {correct} | {pct(row['refused'])} | "
                          f"{pct(row['fabricated'])} |")
        md.append("")
        if answerable:
            in_context = [a for a in answerable if a["needle_in_context"]]
            refused_wrongly = [a for a in in_context if a["abstained"]]
            would_block = [a for a in answerable if a["old_gate_would_refuse"] and a["verdict"] == "pass"]
            out["answers"]["detail"] = {
                "answerable": len(answerable),
                "answer_was_in_context": len(in_context),
                "refused_despite_context": len(refused_wrongly),
                "refused_despite_context_rate": mean(a["abstained"] for a in in_context) if in_context else None,
                "correct_answers_the_old_gate_would_have_blocked": len(would_block),
                "cited_the_excerpt_holding_the_answer": _mean_or_none(
                    [a["cited_covers_needle"] for a in in_context if not a["abstained"]]
                ),
                "uncited_rate": _mean_or_none([a["uncited"] for a in answerable if not a["abstained"]]),
            }
            d = out["answers"]["detail"]
            md += [
                "On the answerable questions:",
                "",
                f"- The excerpts the model was given actually held the answer in {len(in_context)} of "
                f"{len(answerable)} cases.",
                f"- Of those, the model refused anyway in **{len(refused_wrongly)}** "
                f"({pct(d['refused_despite_context_rate'] or 0)}): refusals the gate is no longer "
                "responsible for.",
                f"- The old 0.02 cutoff would have blocked **{len(would_block)}** answers that are in "
                "fact correct.",
                f"- When it answered from a context holding the answer, it cited the right excerpt "
                f"{pct(d['cited_the_excerpt_holding_the_answer'] or 0)} of the time; "
                f"{pct(d['uncited_rate'])} of answers carried no citation at all.",
                "",
            ]
        if unanswerable:
            fabs = [a for a in unanswerable if a["fabricated"]]
            out["answers"]["unanswerable"] = {
                "n": len(unanswerable),
                "refused": mean(a["abstained"] for a in unanswerable),
                "fabricated": mean(bool(a["fabricated"]) for a in unanswerable),
                "examples": [a["answer"][:200] for a in fabs[:3]],
            }
            md += [
                "On the questions the documents cannot answer (the reason the refusal path exists):",
                "",
                f"- {len(unanswerable)} such questions; the model refused "
                f"{pct(out['answers']['unanswerable']['refused'])} of them.",
                f"- It stated a key that was **not** in its excerpts in {len(fabs)} "
                f"({pct(out['answers']['unanswerable']['fabricated'])}).",
                "",
            ]
        times = [a["answer_s"] for a in ans]
        prompts = [a["prompt_tokens"] for a in ans if a["prompt_tokens"]]
        out["answers"]["timing"] = {"median_s": median(times), "max_s": max(times),
                                    "median_prompt_tokens": median(prompts) if prompts else None}
        md += [f"Answer latency: median {median(times):.0f} s, worst {max(times):.0f} s, for a median "
               f"prompt of {median(prompts):.0f} tokens on 4 CPU cores.", ""]

    hn = [h for h in hay if h["variant"] == "needle"]
    hc = [h for h in hay if h["variant"] == "control"]
    if hn:
        timing = {
            "chunks_mean": mean(h["n_chunks"] for h in hn),
            "index_s_needle_mean": mean(h["index_s"] for h in hn),
            "index_s_control_mean": mean(h["index_s"] for h in hc) if hc else None,
            "control_embed_cache_hit_rate": (sum(h["embed_cache_hits"] for h in hc) /
                                             max(1, sum(h["embed_cache_hits"] + h["embed_cache_misses"] for h in hc)))
            if hc else None,
            "query_s_mean": {m: mean(r["query_s"] for r in ret if r["mode"] == m) for m in MODES},
        }
        out["timing"] = timing
        md += [
            "## 8. Run facts",
            "",
            f"- Chunks per haystack: {timing['chunks_mean']:.0f} on average.",
            f"- Indexing (embedding) time: {timing['index_s_needle_mean']:.0f} s per needle haystack"
            + (f", {timing['index_s_control_mean']:.0f} s per control ({pct(timing['control_embed_cache_hit_rate'])} "
               "of its chunks were identical to its twin's and reused)" if hc else "") + ".",
            "- Mean query time: " + ", ".join(f"{m} {v:.2f} s" for m, v in timing["query_s_mean"].items()) + ".",
            "- Environment: " + ", ".join(f"{k} {v}" for k, v in meta.get("versions", {}).items()) + ".",
            "",
        ]

    (results / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    (results / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def regrade(results: Path) -> None:
    """Re-grade the answers already in answers.csv, without calling the LLM again.

    Generating one answer costs minutes of CPU; grading it is string handling. Keeping the two
    separable means a bug in the grading logic — the detector that decides whether a reply is a
    refusal, say — can be fixed without throwing away hours of generation.
    """
    from rag.answer import answer_body, is_refusal

    path = results / "answers.csv"
    rows = read_csv(path)
    if not rows:
        print(f"no answers in {path}")
        return
    wanted = {q["qid"]: q["answer_contains"] for q in load_questions()}
    changed = []
    for row in rows:
        before = row["verdict"]
        body = answer_body(row["answer"])
        flat = re.sub(r"\s+", " ", body).strip().lower()
        expected = wanted.get(int(row["qid"]), [])
        abstained = is_refusal(row["answer"])
        contains = bool(expected) and all(re.sub(r"\s+", " ", e).lower() in flat for e in expected)
        # A stored fabrication can only be narrowed here: the flag already means "mentioned, and in
        # no excerpt", so all that is left to apply is the question-echo rule.
        fabricated = " ".join(k for k in row["fabricated"].split()
                              if MARKERS[k].lower() not in row["question"].lower())
        row["abstained"] = abstained
        row["contains_expected"] = contains
        row["fabricated"] = fabricated
        row["verdict"] = verdict_for(row["expected_abstain"] == "True", abstained, contains,
                                     bool(fabricated), row["needle_in_context"] == "True")
        if row["verdict"] != before:
            changed.append(f"  q{row['qid']:<3} {row['variant']:<9} {before}  ->  {row['verdict']}")
    out = CsvLog(path, ANSWER_FIELDS, append=False)
    out.write([{k: row.get(k, "") for k in ANSWER_FIELDS} for row in rows])
    out.close()
    print(f"re-graded {len(rows)} answers in {path}; {len(changed)} verdict(s) changed")
    print("\n".join(changed))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261206, help="base seed; trial i uses seed + 1 + i")
    p.add_argument("--original-repeats", type=int, default=3, help="rebuilds of the original PDF (determinism check)")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--save-pdfs", default="", help="keep the generated PDFs in this folder (~1 MB each)")
    p.add_argument("--resume", action="store_true", help="skip haystacks already in results/haystacks.csv")
    p.add_argument("--answers", action="store_true", help="also run the LLM on every question and grade it")
    p.add_argument("--answer-trials", type=int, default=2,
                   help="how many trials get graded answers (~4 min per answer on 4 CPU cores)")
    p.add_argument("--summarize", action="store_true", help="only rebuild summary.md/json from existing CSVs")
    p.add_argument("--regrade", action="store_true",
                   help="re-grade answers.csv with the current grading logic (no LLM calls), then summarize")
    args = p.parse_args()
    if args.regrade:
        regrade(Path(args.out))
        summarize(Path(args.out))
    elif args.summarize:
        summarize(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
