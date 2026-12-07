# Haystack experiment: 50 randomized trials + needle-free controls

This folder holds three runs:

| Folder | What it is |
|---|---|
| [`results_before_fixes/`](results_before_fixes/) | retrieval, 50 trials + 50 controls, on the code as it was. The findings below come from this run and are what motivated the fixes. |
| [`results/`](results/) | the same 50 trials re-run after the ingestion and gate fixes |
| [`results_answers/`](results_answers/) | answer grading: Mistral-7B actually run on a subset, needle present vs. removed |

## Findings, before the fixes (2026-12-06: 50 trials + 50 controls + 3 rebuilds, 2 h 51 min on 4 CPU cores)

1. **Repeating the unchanged test is pointless.** Three from-scratch rebuilds of `haystack_test.pdf`
   gave identical rankings and scores (max difference 0).
2. **Retrieval finds the needle; re-ranking matters.** The needle is in the top 5 for 80.7% of
   question×trial pairs with vector search alone, 94.0% with hybrid search, and 100% with the re-ranker
   (Hit@1: 67.8% → 76.7% → 84.2%; chance is 0.4%). Hybrid + re-rank is the app's default.
3. **The "I don't know" gate throws away correct retrievals.** With the needle in the top 5 every time,
   the 0.02 cutoff still refuses 18.9% (95% CI 15.5–22.8%) of answerable questions before the LLM sees
   them, entirely from two phrasings: the misspelled *"whats the hiden kee in the archive"* (refused in
   100% of trials) and *"What is the secret password I should tell no one?"* (68%). Lowering the cutoff to
   0.005 cuts false refusals to 12.7% and catches exactly as many needle-free controls (92.3%), but that
   threshold is fitted to this gibberish test; check it on real documents first.
4. **The control is well separated, but only by ranking, not by any safe fixed number.** For the same
   question, the score with the needle present beat the needle-removed score in 100% of pairs (AUC
   1.000), yet the gap can be tiny: over the population that AUC uses — answerable questions only —
   the lowest needle-present score is 0.000325 against a highest control of 0.000216, a factor of
   1.5 on numbers near 1e-4. Read that figure only against that population; the widest control score
   across *all* questions is 0.646, and it belongs to the unanswerable question in finding 5.
5. **A question about the running header is never caught.** *"Who wrote the Ledger of the Grumbling
   Fountain?"* scores ~0.35 with or without a needle, because every chunk starts with the unstripped
   header "Ledger of the Grumbling Fountain – folio N". It always reaches the LLM.
6. **The re-ranker falls for the distractor on the negation question.** For *"Which key is still valid,
   not the revoked one?"* it ranked the revoked key first in 50/50 trials (valid key always 2nd). Without
   re-ranking the valid key was first in 24%. Whether the LLM then picks the right key is untested.
7. **No reliable depth effect.** Vector-only Hit@1 looks lower for needles on pages 81–160 (45–48% vs.
   62–73%), but the 95% intervals overlap and nothing in vector search depends on page position, so
   this is most likely noise from the surrounding text. The re-ranker is flat (75–80%) across depth.

Full tables: [`results_before_fixes/summary.md`](results_before_fixes/summary.md).

## Findings: retrieval after the fixes (2026-12-07: the same 50 seeds re-run, 3 h 7 min)

The seeds are shared, so trial *i* is built from the same shuffled lines with the needles on the same
pages in both runs. Only the ingestion code differs, which makes this a paired comparison on identical
inputs; the intervals below are a percentile bootstrap over whole trials on the per-trial *difference*.
Full tables: [`before_after.md`](before_after.md), [`results/summary.md`](results/summary.md).

1. **The shipped path was already at its ceiling, so it did not move.** `hybrid_rerank` finds the needle
   in the top 5 in 100% of pairs before and after. Paired differences: Hit@1 +0.002 (95% CI −0.009 to
   +0.013), MRR@5 −0.001 (−0.008 to +0.005) — both intervals contain zero. **The fixes did not improve
   the default pipeline's ranking, and claiming otherwise would be unsupported.**
2. **What did improve is retrieval without the re-ranker.** Dense Hit@5 +0.084 (+0.049 to +0.122), dense
   MRR@5 +0.067 (+0.032 to +0.103); hybrid Hit@1 +0.080 (+0.044 to +0.113), hybrid Hit@5 +0.056 (+0.031
   to +0.080), hybrid MRR@5 +0.079 (+0.051 to +0.106). All six intervals exclude zero. This matters only
   to someone running with `RAG_RERANKER=""`, where the cross-encoder is not there to paper over a worse
   candidate ordering.
3. **The header fix removed the one score that was confidently wrong.** *"Who wrote the Ledger of the
   Grumbling Fountain?"* is unanswerable — the document names no author — yet on the needle-free control
   it used to score up to **0.646** (median 0.377), because every chunk began with the running header
   "Ledger of the Grumbling Fountain – folio N". After stripping headers its worst control score is
   **0.0009** (median 0.0002). A gate at any threshold would have let the old version through; it now
   fails closed.
4. **There is still no defensible fixed threshold, and the fixes did not create one.** Over the
   population the separation AUC actually uses (answerable questions, needle present vs. the same
   question with the needle removed), the margin is 0.000306 against 0.000165 — perfect separation
   (AUC 1.000) but a factor of 1.9 on numbers near 1e-4. The sweep on the post-fix run still costs
   10.0% false refusals at a 0.001 cutoff and 19.1% at 0.02, while every cutoff catches 100% of
   controls. This is why `RAG_MIN_RERANK_SCORE` ships at 0.
5. **The negation distractor is completely unchanged.** For *"Which key is still valid, not the revoked
   one?"* the re-ranker put the revoked key first in 50 of 50 trials (Hit@1 0.0%), exactly as before.
   Hit@5 is 100%, so the right chunk does reach the LLM; whether the model then picks the right key is
   a generation question, not a retrieval one.
6. **The apparent depth effect reproduced, which is not evidence that it is real.** Dense Hit@1 dips to
   48.3% for needles on pages 81–120 against 68–72% elsewhere, the same shape as the first run. Because
   both runs use the same seeds, the needle positions and surrounding text are *identical* — a
   trial-specific quirk reproduces exactly as faithfully as a genuine effect would. Nothing in vector
   search depends on page position, so this remains most likely noise, and the re-run adds no
   independent information either way.

## Findings: the answers (65 generations, Mistral-7B-Instruct-v0.2 Q4_K_M on CPU, 2 h 15 min)

Full tables: [`results_answers/summary.md`](results_answers/summary.md). Every question reached the
model — the hard relevance cutoff is off by default now, so a refusal here is the model's own
decision rather than the gate's.

| arm | questions | n | answered correctly | refused | fabricated a key |
|---|---|---|---|---|---|
| original (needle on p. 137) | answerable | 9 | 88.9% | 11.1% | **0** |
| original | unanswerable | 4 | — | 100% | **0** |
| randomised haystack | answerable | 18 | 100% | 11.1% | **0** |
| randomised haystack | unanswerable | 8 | — | 100% | **0** |
| **needle removed (control)** | unanswerable | 26 | — | **100%** | **0** |

1. **Removing the gate did not produce hallucinations.** Across 38 questions the documents cannot
   answer — 26 of them on control documents with the needle cut out — the model refused every one,
   and never once stated a key that was not in its excerpts. This is the result the gate removal
   needed: the grounded prompt, not the score cutoff, is what was holding the line.
2. **The gate was costing correct answers.** The excerpts held the answer in 27 of 27 answerable
   cases; the old 0.02 cutoff would have blocked **3 answers that are in fact correct**.
3. **Citations are accurate.** Every answer cited at least one excerpt, and when the context held
   the answer the citation pointed at the excerpt holding it **100%** of the time.
4. **One false refusal class remains, and it is the model's.** The same 3 answerable questions
   (11.1%) were refused with the answer in front of them — concentrated in "What is the secret
   password I should tell no one?", where the document says *hidden key* and never says *password*.
   Whether a prompt rule fixes that without costing refusal accuracy is measured separately in
   [`../prompt_ab/`](../prompt_ab/).
5. **Latency:** median 115 s, worst 163 s per answer, for a median prompt of 1,891 tokens on 4 CPU
   cores. Fitted across all 65: **77 s per 1,000 prompt tokens** against **0.385 s per generated
   token**, and answers run 23 generated tokens median — see `REPORT_ADDENDUM.md` §3.

### The grading was wrong before it was right

Worth recording, because it is the main threat to any number above. The first pass of this run
graded **38 of its 65 answers incorrectly**, every one of them in the direction of making the
pipeline look worse:

- A reply that was *exactly* the instructed refusal sentence was scored as an answer, because the
  app appends an italic caveat after a weak-match answer and the detector measured the length of the
  whole reply, footnote included.
- Two refusals on control documents were scored as **fabrications** — the model had repeated a key
  named in the question in order to deny finding it ("There is no mention of VELVET-OTTER-4729 in
  any of the excerpts").
- A refusal with the answer in context was scored "wrong answer", hiding which half of the pipeline
  had failed.

All three judged a reply by its surface form instead of what it asserts. The verdicts in
`results_answers/` come from `--regrade`, which re-scores the stored answers with the current logic
and no LLM calls; `tests/test_grading.py` and `tests/test_answer.py` now pin the rules.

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
| `<run>/config.json` | seeds, every `RAG_*` setting, library versions, start/end time |
| `<run>/haystacks.csv` | one row per haystack: needle pages/lines, chunk counts, timings |
| `<run>/retrieval.csv` | one row per haystack × question × mode: ranks, scores, gate, top-20 ids |
| `<run>/answers.csv` | with `--answers`: one row per answer, with verdict, citations and timings |
| `<run>/summary.md`, `<run>/summary.json` | the tables |

## Reproduce

```bash
pip install -r requirements.txt          # llama-cpp-python is only needed with --answers
python experiments/haystack_50/run_experiment.py                # ~3 h on a 4-core CPU, minutes on a GPU
python experiments/haystack_50/run_experiment.py --regrade       # re-grade stored answers, no LLM calls
python experiments/haystack_50/run_experiment.py --trials 3     # pilot
python experiments/haystack_50/run_experiment.py --resume       # continue after an interruption
python experiments/haystack_50/run_experiment.py --summarize    # rebuild the tables from the CSVs
python experiments/haystack_50/run_experiment.py --save-pdfs experiments/haystack_50/pdfs   # keep the 100 PDFs (~3 MB each)
```

Seeds are fixed (`--seed 20261206`; trial *i* uses seed + 1 + *i*), so the same haystacks are rebuilt
every time. The first run downloads the BGE models from Hugging Face and NLTK sentence data.

## Limitations (read before quoting a number)

1. **The answer arm is a subset.** Grading all 50 trials would mean ~1,300 Mistral-7B generations,
   about 3 days at 115 s each on these 4 cores. The 65 graded answers cover the original document
   plus 2 randomised trials and their controls — enough to show zero fabrications across 38
   unanswerable questions, not enough for a tight interval on an 11% refusal rate. The retrieval
   numbers are the ones that run across all 50 trials.
2. **Still a synthetic test.** The haystack is gibberish, so the needles are the only English sentences
   in it. That makes keyword search unusually easy, and the results say nothing about tables, OCR or
   real financial documents. The experiment measures this test more rigorously; it does not make it
   representative.
3. **Fixed wording.** All trials use the same 13 questions, so per-question results show how the
   pipeline treats *those phrasings*, not phrasing in general.
4. **Speed-up caches.** Within a trial pair, embeddings and re-rank scores are memoized by exact text,
   so a control reuses its twin's unchanged chunks. The values are the model's own outputs for identical
   inputs; the determinism check runs with caches off.
5. **Library versions.** The run used the versions recorded in each run's `config.json` (transformers
   5.x, sentence-transformers 6.x), which are newer than the project was originally written against.
   `requirements.txt` has since been given upper bounds covering exactly that tested set.
