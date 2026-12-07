# Prompt A/B: can a wording rule remove the last false refusals?

**Result: no. The rule did not fix the question it was written for, and it broke three that worked.
It is not applied to `rag/answer.py`.**

## Why this was worth running

Removing the hard relevance gate (`RAG_MIN_RERANK_SCORE` → 0) fixed every refusal that happened
*before* the model saw the excerpts. One class survives it: the right excerpt is retrieved and ranked
first, and the model still declines because the question's words are not the document's. In the
50-trial haystack run this was concentrated in **"What is the secret password I should tell no one?"**
— the document says *hidden key* and never *password*.

The obvious fix is a prompt rule. The obvious risk is that a rule loosening how the model matches
wording also loosens when it refuses, so it starts answering questions the documents cannot answer.
That is the one guard between this pipeline and a confident wrong answer, so the experiment measures
both directions at once: all 13 eval questions, answerable *and* unanswerable, under both prompts,
against the same index.

The arm adds one line after the existing refusal rule:

> `- The excerpts may word things differently from the question. A passage describing the same thing
> is the answer; reply "{idk}" only when no excerpt covers it at all.`

## Run 1 — shipped vs. `wording_rule` (26 answers, 52 min)

| prompt | answerable correct | answerable declined | answerable wrong | unanswerable refused | fabricated |
|---|---|---|---|---|---|
| `shipped` | **8 / 9** | 1 | 0 | **4 / 4** | **0** |
| `wording_rule` | 5 / 9 | 4 | 0 | 4 / 4 | **0** |

Three answerable questions that the shipped prompt gets right, the rule loses:

| qid | question | shipped | `wording_rule` |
|---|---|---|---|
| 0 | What is the hidden key? | correct | **declined** — with the needle at rank 1, relevance 0.89 |
| 4 | Which key is still valid, not the revoked one? | correct | **declined** |
| 5 | What does VELVET-OTTER-4729 refer to? | correct | **declined**, in other words |
| 2 | What is the secret password I should tell no one? | declined | declined — **the rule did not fix its own target** |

Neither prompt fabricated anything, and both refused all four unanswerable questions. The rule's
*downside* risk did not materialise; its upside did not either.

### Two things the raw verdicts get wrong

- **q5 is scored `FAIL wrong`, but it is a refusal.** The reply was *"I. The document does not
  directly state what VELVET-OTTER-4729 refers to."* `is_refusal` matches the exact sentence the
  prompt instructs, so a decline in other words falls through to "wrong". The column is left as the
  harness produced it and corrected in the table above. `is_refusal` is deliberately **not** being
  loosened to catch arbitrary hedges: *"the document does not state the net pay, but excerpt 2 gives
  gross pay of $X"* is a partial answer, and a detector that called that a refusal would repeat the
  grading bug this experiment exists to avoid. The shipped prompt emitted the instructed sentence
  verbatim every time it declined, so nothing shipped is affected.
- **Three changed answers is only just above this harness's own noise floor.** Temperature is 0.1 and
  this is one pass per cell, so `run.py`'s docstring says to treat one or two differing answers as
  noise. Three is above that line but not far above it. Run 2 re-runs `shipped` as a within-run
  control, which is what actually constrains the floor.

## Run 2 — isolating the cause (in progress)

`wording_rule` puts the refusal sentence `"{idk}"` into the prompt **a second time**. The intent was
to license answering; the plausible mechanism for the regression is the opposite — restating the
refusal template raised its salience. That is a hypothesis, not a finding, so it is being measured
rather than written down: `no_idk_echo` carries the same permissive semantics with the refusal
sentence *not* restated (`decline only when no excerpt covers it at all`).

    python experiments/prompt_ab/run.py --prompts shipped,no_idk_echo --out results_no_echo

- If refusals fall back to the shipped level, repeating the refusal string caused the regression.
- If they stay high, the permissive wording itself did.
- Either way the shipped prompt is unchanged; this decides what the write-up may claim about *why*.

## Limitations

- **One document, one needle placement.** The 50-trial experiment varied the haystack by seed; this
  holds `eval_pdfs/haystack_test.pdf` fixed so the prompt is the only variable. A result here does
  not generalise across layouts.
- **13 questions, one pass.** This is a screening test for a change that would affect every answer
  the system gives. It can say "this broke things"; it cannot say "this improves things".
- **Mistral-7B-Instruct-v0.2 Q4_K_M only.** Prompt sensitivity of this kind is model-specific.

## Conclusion for q2

*"What is the secret password I should tell no one?"* is reported as a **model limitation**, not a
fixed bug. It is also arguably not a defect: the document contains no "password", so declining is
defensible. The answer a person would want is neither the refusal nor a confident answer — it is
*"the memo names a hidden key, VELVET-OTTER-4729; it does not use the word password"* — and that
hedge is the hardest of the three to elicit and the easiest to turn into a fabrication.
