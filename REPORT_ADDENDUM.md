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

The lever does not reach the cost, and the reason is worth stating precisely rather than as a
slogan. Fitting answer time against both token counts over 52 graded answers on this container:

```
answer_s = 0.0775 x prompt_tokens  +  0.385 x generated_tokens  -  42      (R^2 = 0.57)
           77 s per 1,000 prompt tokens      2.6 generated tokens/s
```

At the median observed prompt of 1,958 tokens and the median answer of 23 tokens, that is **152 s
of prompt against 9 s of generation** — the prompt costs about seventeen times what the answer does.

The interesting part is *why*, because it is not the obvious reason. A generated token is **five
times more expensive** than a prompt token (0.385 s vs 0.0775 s); there are simply **85 times more
prompt tokens**. Volume beats unit cost by a wide margin.

Which makes `max_tokens` not merely a weak lever but an inert one here. The answers this pipeline
produces are short — **median 23 generated tokens, longest 52** — against a `RAG_MAX_TOKENS` default
of 512. The cap is never what stops the model, so lowering it cannot save time. The levers that do
move CPU latency are the ones that shrink the prompt: fewer excerpts (`RAG_TOP_K`), smaller chunks,
`RAG_RERANKER=""` at a quality cost, or a GPU.

Read the fit with its limits. The prompt sizes span only 1,215–2,221 tokens, so it says nothing
about prompts outside that band. R² of 0.57 leaves real variance unexplained, and the −42 s
intercept is not physical: it absorbs llama.cpp reusing the cached prefix that consecutive calls
share, so the *marginal* cost of a token is what these coefficients measure, not the cost of
ingesting a prompt cold. An earlier single cold measurement on this same container put prefill at
~7 tokens/s rather than the ~13 implied here, which is consistent with caching helping the
repeated-call case and is the more likely figure for a first question after startup.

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
