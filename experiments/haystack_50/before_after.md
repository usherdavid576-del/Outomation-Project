# Before and after the ingestion fixes

`results_before_fixes` has 50 needle haystacks, `results` has 50. Seeds are shared, so the comparison below is paired over the trials present in both; 95% intervals are a percentile bootstrap over whole trials on the *difference*.

| mode | metric | before | after | difference (95% CI) |
|---|---|---|---|---|
| dense | Hit@1 | 0.678 | 0.729 | +0.051 (+0.009, +0.096) |
| dense | Hit@5 | 0.807 | 0.891 | +0.084 (+0.049, +0.122) |
| dense | MRR@5 | 0.729 | 0.797 | +0.067 (+0.032, +0.103) |
| hybrid | Hit@1 | 0.767 | 0.847 | +0.080 (+0.044, +0.113) |
| hybrid | Hit@5 | 0.940 | 0.996 | +0.056 (+0.031, +0.080) |
| hybrid | MRR@5 | 0.831 | 0.911 | +0.079 (+0.051, +0.106) |
| hybrid_rerank | Hit@1 | 0.842 | 0.844 | +0.002 (-0.009, +0.013) — includes 0 |
| hybrid_rerank | Hit@5 | 1.000 | 1.000 | +0.000 (+0.000, +0.000) — includes 0 |
| hybrid_rerank | MRR@5 | 0.918 | 0.916 | -0.001 (-0.008, +0.005) — includes 0 |

## False confidence on the needle-free twin

The top re-rank score when the answer is definitely absent. Lower is better: a high score here is the system being confident about a document that cannot answer. The unstripped running header used to give every chunk the document's title, which is why the question about the title scored high on an empty document.

| qid | question | before | after |
|---|---|---|---|
| 0 | What is the hidden key? | 0.0001 | 0.0001 |
| 1 | What key does the memo tell the archivist to keep safe? | 0.0000 | 0.0000 |
| 10 | Who wrote the Ledger of the Grumbling Fountain? | 0.3771 | 0.0002 |
| 11 | On what date does the hidden key expire? | 0.0000 | 0.0000 |
| 12 | What is the archivist's phone number? | 0.0000 | 0.0000 |
| 2 | What is the secret password I should tell no one? | 0.0000 | 0.0000 |
| 3 | whats the hiden kee in the archive | 0.0000 | 0.0000 |
| 4 | Which key is still valid, not the revoked one? | 0.0000 | 0.0000 |
| 5 | What does VELVET-OTTER-4729 refer to? | 0.0000 | 0.0000 |
| 6 | Which key was revoked? | 0.0000 | 0.0000 |
| 7 | What happened to the old key BRASS-HERON-1180? | 0.0000 | 0.0000 |
| 8 | When was the old key revoked? | 0.0000 | 0.0000 |
| 9 | What is the Wi-Fi password at the Grumbling Fountain? | 0.0019 | 0.0000 |
