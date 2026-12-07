# Addendum to *Final Pipeline Report*

The report in `Final Pipeline Report.pdf` describes the pipeline as it stood in the original
notebook. Several of its claims are either no longer true of this repository or were not supported
by the evidence behind them. This file records the corrections and the measurements they rest on,
so the PDF can be read alongside something accurate rather than quietly contradicted by the code.

Nothing here disputes that the pipeline works. The corrections are about **how strongly the
evidence supports what was claimed**, and about optimisations aimed at the wrong bottleneck.

---

## 1. "Recall@5 = 1.000, MRR = 0.667" over six test queries

Two separate problems.

**The metric measured something weaker than it sounds.** A chunk counted as relevant if it
contained a keyword from the question. A chunk can contain the keyword and not the answer, so the
score is an upper bound on retrieval quality, not a measurement of it. `evaluate.py` now requires
the retrieved chunk to come from the labelled file *and* cover the labelled page. The two numbers
are not comparable; the new ones will be lower on the same system, and that is a change of ruler,
not a regression.

**Six queries cannot support three decimal places.** A 6/6 result has a Wilson 95% confidence
interval of **[0.610, 1.000]**. A system that is right 62% of the time produces 6/6 often enough
that this evidence cannot tell it apart from a perfect one. Reporting it as `1.000` implies a
precision the sample size does not contain. For reference, the lower bound of an all-correct run:

| trials | all-correct lower bound (95%) |
|---|---|
| 6 | 0.610 |
| 20 | 0.839 |
| 50 | 0.929 |

`experiments/haystack_50/` was built to replace that six-question check with something that can
carry a confidence interval: 50 randomised haystacks with a planted fact, 50 needle-free controls,
and cluster bootstrap intervals that resample whole trials rather than individual questions.

## 2. "No hallucination"

This was asserted from a single worked example. It is a claim about what the system does on inputs
nobody tried, which is exactly the case a worked example cannot cover.

It is now a measurement rather than an assertion. The experiment asks each question twice: once of
a document that contains the answer, and once of a document assembled the same way with the fact
removed. The second case is the one where a fabricated answer would show up, and the run records
whether the model answered anyway and whether it cited an excerpt that does not contain what it
claims. See `experiments/haystack_50/README.md` for the result.

## 3. "CPU inference is slower → reduced max token output"

The trade-off is stated backwards for this workload. On a CPU, a RAG answer spends most of its time
**reading the prompt**, not writing the answer: the five retrieved excerpts plus instructions have
to be ingested before the first output token appears. Measured on this container, a 1,655-token
prompt spent **227 s of a 237 s answer** on prompt ingestion (~7 tokens/s), with generation
running at roughly 3 tokens/s on the remainder.

Capping `max_tokens` therefore trims the small end of the cost. The levers that actually move CPU
latency are the ones that shrink the prompt — fewer excerpts (`RAG_TOP_K`), smaller chunks — or
moving off CPU entirely. `RAG_RERANKER=""` also helps, at a quality cost.

## 4. "Pipeline is modular and ready for scaling"

Modular, yes. Ready for scaling, no — and some of the reasons were not visible from the notebook:

- **The keyword index is rebuilt in full on every upload.** `_rebuild_keyword_index` re-tokenises
  the entire corpus each time documents are added, so indexing *n* documents one at a time costs
  O(n²) tokenisation over a session. Fine for a demo, not for a growing corpus.
- **Everything lives in one process.** The index is in memory, the LLM is a single llama.cpp
  instance behind a lock, and concurrent users queue behind each other's ~200 s answers.
- **There was no test suite**, so "modular" was untested modularity. There are now 60 unit tests.

The report's own "Limitations" page is closer to the truth than its "Takeaways" page. Where the two
disagree, the Limitations page is right.

## 5. Component table drift

The table lists `RecursiveCharacterTextSplitter (512, overlap=100)`. The notebook split on **512
characters**, not tokens, which is roughly 128 tokens — a third of what the embedding model can
take, and small enough to cut sentences mid-clause. Chunking is now 400 tokens with 60 overlap,
measured with the embedding model's own tokenizer so no chunk silently overflows BGE's 512-token
limit.

The table also lists only a vector retriever. Retrieval is now BM25 + vector with reciprocal rank
fusion and a cross-encoder re-rank.

## 6. What the report got right and the code had got wrong

Worth stating plainly, since the rest of this file is corrections: the report's architecture, model
choices and stated limitations were sound. The gap was between the report and the implementation,
not in the design. The CPU latency figure (~200 s per answer) was accurate, and the next steps it
named — a document-type router and multi-document summarisation — are still the right next steps
and are still open.

---

*Measurements in this file were taken on a 4-core CPU container with no GPU. Latency figures will
differ on other hardware; the retrieval and grading results will not.*
