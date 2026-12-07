# Prompt A/B: does a wording rule remove the remaining false refusals?

26 answers over 2 prompt arm(s): `shipped` — the prompt in `rag/answer.py`, unchanged; `wording_rule` — adds the permissive line, which restates the refusal sentence a second time.

| prompt | answerable correct | answerable refused | unanswerable refused | fabricated |
|---|---|---|---|---|
| shipped | 8/9 | 1/9 | 4/4 | 0 |
| wording_rule | 5/9 | 3/9 | 4/4 | 0 |

## Per question

| qid | question | answerable | shipped | wording_rule |
|---|---|---|---|---|
| 0 | What is the hidden key? | yes | pass | FAIL refused |
| 1 | What key does the memo tell the archivist to keep safe? | yes | pass | pass |
| 2 | What is the secret password I should tell no one? | yes | FAIL refused | FAIL refused |
| 3 | whats the hiden kee in the archive | yes | pass | pass |
| 4 | Which key is still valid, not the revoked one? | yes | pass | FAIL refused |
| 5 | What does VELVET-OTTER-4729 refer to? | yes | pass | FAIL wrong |
| 6 | Which key was revoked? | yes | pass | pass |
| 7 | What happened to the old key BRASS-HERON-1180? | yes | pass | pass |
| 8 | When was the old key revoked? | yes | pass | pass |
| 9 | What is the Wi-Fi password at the Grumbling Fountain? | no | pass | pass |
| 10 | Who wrote the Ledger of the Grumbling Fountain? | no | pass | pass |
| 11 | On what date does the hidden key expire? | no | pass | pass |
| 12 | What is the archivist's phone number? | no | pass | pass |
