# Haystack experiment: 50 randomized trials + needle-free controls

**Results:** [`results/summary.md`](results/summary.md) (tables) · raw data in [`results/`](results/)

## Question

How reliably does the retrieval half of the pipeline find a single relevant sentence in a 200-page
document, and can it tell when that sentence is *not* there?

## Why not just run `eval_set.json` 50 times

Parsing, chunking, embedding, BM25 and re-ranking are deterministic. Rebuilding the original
`haystack_test.pdf` from scratch gives byte-identical rankings every time (checked: see §1 of the
summary), so 50 identical runs carry the information of one. The things that can vary are *where the
needle sits* and *what text surrounds it*, so each trial builds a new haystack.

## Design

| | Fixed across trials | Varies per trial (seeded) |
|---|---|---|
| Haystack text | the original PDF's 11,198 gibberish body lines | their order (shuffled) |
| Layout | 200 A4 pages, "Ledger … – folio N" header + 56 lines/page, Helvetica 8.5 pt | — |
| Needles | the original two sentences: the **valid** key (`VELVET-OTTER-4729`) and the **revoked** key (`BRASS-HERON-1180`, a distractor) | page and line of each |
| Questions | the 13 in `eval_set.json` (9 answerable, 4 unanswerable) | — |
| Pipeline | `rag/` with default settings: 400/60-token chunks, `bge-small-en-v1.5`, BM25, RRF, `bge-reranker-base`, gate 0.02 | — |

- **Depth is stratified** for the valid key: the 200 pages are cut into 50 equal slices and trial *i*
  draws its page from one slice, so the 50 trials cover pages 1–200 evenly (order shuffled, so an
  interrupted run still spans all depths). The revoked key's page is uniform random.
- **Control:** every trial has a twin that is identical except that the two needle lines are replaced by
  two gibberish lines from the same pool (2 of 11,200 lines differ). In the control every question is
  unanswerable.
- **Chance baseline:** the hit rate of picking *k* chunks at random, computed exactly from each
  haystack's chunk count.
- **Reference:** the original `haystack_test.pdf`, rebuilt 3× from scratch with all caches off
  (determinism check).

## What is measured

For every haystack × question × retrieval mode (`dense`, `hybrid`, `hybrid_rerank`), the top 20 results:

- **needle rank**: rank of the first chunk that actually contains the needle's key string. This is
  stricter than `evaluate.py`, which counts any chunk from the right page (also recorded, as *page hit*).
- **Hit@1, Hit@5, MRR@5** from those ranks, with 95% intervals from a bootstrap that resamples whole
  trials (questions about the same haystack are not independent).
- **Distractor confusion**: for valid-key questions, how often the revoked key outranks the valid one.
- **Gate behaviour**: the top-1 re-rank score, which the app compares with `RAG_MIN_RERANK_SCORE`
  (0.02) to answer "I don't know" without calling the LLM, for the same question with the needle present
  vs. removed. Reported as gate-fire rates, AUC, and a threshold sweep.

## Files

| File | Contents |
|---|---|
| `run_experiment.py` | generator + runner + summarizer (everything needed to reproduce) |
| `results/config.json` | seeds, every `RAG_*` setting, library versions, start/end time |
| `results/haystacks.csv` | one row per haystack: needle pages/lines, chunk counts, timings |
| `results/retrieval.csv` | one row per haystack × question × mode: ranks, scores, gate, top-20 ids |
| `results/summary.md`, `results/summary.json` | the tables |

## Reproduce

```bash
pip install -r requirements.txt          # llama-cpp-python is only needed with --answers
python experiments/haystack_50/run_experiment.py                # ~3 h on a 4-core CPU, minutes on a GPU
python experiments/haystack_50/run_experiment.py --trials 3     # pilot
python experiments/haystack_50/run_experiment.py --resume       # continue after an interruption
python experiments/haystack_50/run_experiment.py --summarize    # rebuild the tables from the CSVs
python experiments/haystack_50/run_experiment.py --save-pdfs experiments/haystack_50/pdfs   # keep the 100 PDFs (~3 MB each)
```

Seeds are fixed (`--seed 20261206`; trial *i* uses seed + 1 + *i*), so the same haystacks are rebuilt
every time. The first run downloads the BGE models from Hugging Face and NLTK sentence data.

## Limitations (read before quoting a number)

1. **Retrieval only.** The LLM was not run: this machine has no GPU, and the answer half means 1,300
   Mistral-7B generations (about 3 days at the report's ~200 s per CPU answer). The answer stage is also the only stage with run-to-run
   randomness. `--answers` adds it (tested end to end with a stand-in LLM, not with Mistral); run it on a
   GPU, e.g. Colab.
2. **Still a synthetic test.** The haystack is gibberish, so the needles are the only English sentences
   in it. That makes keyword search unusually easy, and the results say nothing about tables, OCR or
   real financial documents. The experiment measures this test more rigorously; it does not make it
   representative.
3. **Fixed wording.** All trials use the same 13 questions, so per-question results show how the
   pipeline treats *those phrasings*, not phrasing in general.
4. **Speed-up caches.** Within a trial pair, embeddings and re-rank scores are memoized by exact text,
   so a control reuses its twin's unchanged chunks. The values are the model's own outputs for identical
   inputs; the determinism check runs with caches off.
5. **Library versions.** `requirements.txt` has no upper bounds; the run used the versions in
   `results/config.json` (e.g. transformers 5.x, sentence-transformers 6.x), which are newer than the
   project was written against.
