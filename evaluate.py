"""Measure retrieval (and optionally answer) quality against a labelled question set.

    python evaluate.py --pdfs path/to/pdf_folder --eval eval_set.json [--k 5] [--answers] [--json-out results.json]

Eval file: a JSON list of items such as
    {"question": "...", "source_file": "paystub.pdf", "pages": [1], "answer_contains": ["$1,234.56"]}
    {"question": "...", "unanswerable": true}

A retrieved chunk counts as relevant only if it comes from the labelled file AND covers one of the
labelled pages (empty "pages" = any page of that file). Keyword matching alone is not enough.
Retrieval is compared across modes (dense / hybrid / hybrid_rerank) at the same k.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from statistics import mean

from rag.config import CONFIG
from rag.ingest import IngestError, parse_pdf
from rag.knowledge_base import RETRIEVAL_MODES, Hit, KnowledgeBase


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_relevant(meta: dict, item: dict) -> bool:
    if meta.get("source_file") != item["source_file"]:
        return False
    pages = item.get("pages") or []
    return not pages or any(meta["page_start"] <= p <= meta["page_end"] for p in pages)


def first_relevant_rank(hits: list[Hit], item: dict):
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit.meta, item):
            return rank
    return None


def load_items(path: str) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for i, item in enumerate(items):
        if "question" not in item:
            sys.exit(f"eval item {i}: missing 'question'")
        if not item.get("unanswerable"):
            if "source_file" not in item:
                sys.exit(f"eval item {i}: needs 'source_file' (or \"unanswerable\": true)")
            if item["source_file"].startswith("REPLACE"):
                print(f"warning: eval item {i} still has a placeholder source_file", file=sys.stderr)
    return items


def build_kb(pdf_dir: str) -> KnowledgeBase:
    kb = KnowledgeBase()
    docs = []
    for path in sorted(Path(pdf_dir).glob("*.pdf")):
        try:
            docs.append(parse_pdf(str(path)))
        except IngestError as exc:
            print(f"skipped {path.name}: {exc}", file=sys.stderr)
    added, chunks, _ = kb.add(docs)
    print(f"Indexed {len(added)} PDFs into {chunks} chunks.\n")
    return kb


def eval_retrieval(kb: KnowledgeBase, items: list[dict], k: int) -> dict:
    labelled = [it for it in items if not it.get("unanswerable")]
    if not labelled:
        print("No labelled (answerable) questions; skipping retrieval metrics.")
        return {}
    modes = [m for m in RETRIEVAL_MODES if m != "hybrid_rerank" or CONFIG.reranker_model]
    results = {}
    for mode in modes:
        ranks = [first_relevant_rank(kb.retrieve(it["question"], k, mode=mode), it) for it in labelled]
        results[mode] = {
            f"hit@{k}": mean(r is not None for r in ranks),
            f"mrr@{k}": mean(1 / r if r else 0.0 for r in ranks),
            "ranks": ranks,
        }

    print(f"=== Retrieval: {len(labelled)} labelled questions, k={k} ===")
    print(f"{'mode':<15}{'Hit@' + str(k):>9}{'MRR@' + str(k):>9}")
    for mode, r in results.items():
        print(f"{mode:<15}{r[f'hit@{k}']:>9.3f}{r[f'mrr@{k}']:>9.3f}")
    print("\nRank of first relevant chunk per question ('-' = not in top k):")
    print("  " + " | ".join(f"{m:>13}" for m in results) + " | question")
    for i, it in enumerate(labelled):
        cells = " | ".join(f"{(results[m]['ranks'][i] or '-'):>13}" for m in results)
        print(f"  {cells} | {it['question'][:70]}")
    print()
    return results


def eval_answers(kb: KnowledgeBase, items: list[dict], k: int) -> list[dict]:
    from rag.answer import IDK, SOURCES_SEPARATOR, answer_stream

    rows = []
    print(f"=== Answers: {len(items)} questions (hybrid_rerank, k={k}) ===")
    for it in items:
        final = ""
        for final in answer_stream(kb, it["question"], top_k=k):
            pass
        body = final.split(SOURCES_SEPARATOR, 1)[0]
        abstained = _norm(IDK).rstrip(".") in _norm(body)
        expected = it.get("answer_contains") or []
        if it.get("unanswerable"):
            verdict = "pass" if abstained else "FAIL (answered an unanswerable question)"
        elif not expected:
            verdict = "abstained" if abstained else "ungraded (add answer_contains)"
        else:
            missing = [e for e in expected if _norm(e) not in _norm(body)]
            verdict = "pass" if not missing and not abstained else f"FAIL (missing {missing})"
        rows.append({"question": it["question"], "answer": final, "verdict": verdict})
        print(f"- {verdict:<10} {it['question'][:80]}")

    graded = [r for r in rows if r["verdict"] == "pass" or r["verdict"].startswith("FAIL")]
    if graded:
        print(f"\nAnswer accuracy: {mean(r['verdict'] == 'pass' for r in graded):.3f} over {len(graded)} graded")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdfs", required=True, help="folder of PDFs to index")
    parser.add_argument("--eval", required=True, help="eval set JSON")
    parser.add_argument("--k", type=int, default=CONFIG.default_top_k)
    parser.add_argument("--answers", action="store_true", help="also run the LLM and grade answers (slow on CPU)")
    parser.add_argument("--json-out", help="write full results to this file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    items = load_items(args.eval)
    kb = build_kb(args.pdfs)
    out = {"k": args.k, "retrieval": eval_retrieval(kb, items, args.k)}
    if args.answers:
        out["answers"] = eval_answers(kb, items, args.k)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
