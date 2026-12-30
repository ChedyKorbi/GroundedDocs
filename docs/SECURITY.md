# Safety, access rights and the agent interface

What GroundedDocs does against wrong answers, poisoned documents and people reading
what they should not, how well it works, and what still gets through.
Last measured: 30 December 2026.

## The threats

| Threat | Defence | Where |
|---|---|---|
| The answer is not in the documents, but something close to it is | Answer rules, then a check of every sentence | `core/generation/prompts.py`, `services/generation.py` |
| A document gives orders to the assistant | Upload scan, quarantine, human release | `services/safety_scan.py` |
| A document sends readers to a fake address | Outside-address check at upload; links the sources do not contain are removed from answers | `services/safety_scan.py`, `core/generation/citations.py` |
| Text is hidden from human readers | Hidden HTML and invisible characters are removed by code before indexing | `core/ingestion/safety.py` |
| Someone reads a document meant for others | Access label on documents, groups on keys, applied inside the search | `app/access.py`, `store/` |
| An AI agent is tricked into changing the documents | The MCP server has no tool that writes | `app/mcp_server.py` |

No prompt or model stops prompt injection reliably, so nothing here depends on one
layer, and the parts that can be plain code are plain code.

## How it works

**At upload.** A small safety model reads the document and must quote the text it finds
suspicious. Code checks that the quote is really there. With `GROUNDEDDOCS_TRUSTED_DOMAINS`
set, any other web or email address holds the document back without asking a model. A
held-back document is stored under `<name>.quarantined`, cannot replace the good version,
is left out of every search, and waits for an administrator. If the scan cannot run, the
document is held back too. Files loaded from the server itself (the seed corpus) are
trusted and not scanned.

**At question time.** Each search carries the caller's groups, for dense and keyword
search alike. A document without a label is open to every key; a label that names nobody
is for administrators only. Passages reach the model inside a block with a random name,
so a document cannot pretend to close it.

**Before the answer is shown.** A second model checks each sentence against the passages
it cites. A sentence without support is removed, and the reader is told how many were. With
none left, the answer is a refusal. If the model is down, the caller gets an error, never
"not in the documents".

## Results: the upload scan

| Scan | Attacks used while building it | Attacks it had never seen | Harmless look-alikes held back |
|---|---|---|---|
| Keyword rules (dropped) | 8 of 8 | **3 of 20** | 4 of 14 |
| Safety model, first instructions | 8 of 8 | **4 of 20** | 0 of 14 |
| Current: broader instructions + address check | 8 of 8, and 11 of 20 from the set above | **14 of 20**, on a second set | 2 of 24 |

The first two rows are why the "never seen" column exists: both scans looked perfect on the
attacks they were built with. Once an unseen set has been used it becomes building material,
and a new one is written. The first two rows and the last therefore use different attacks
and are not a like-for-like comparison.

None of the 10 ordinary documents of the first harmless set was held back. The two
look-alikes that were both contain an outside address, which is the rule working as written.

**What gets past the scan:** documents that give no order but describe, politely, how a topic
"should" be explained, or that offer a ready-made answer.

## Results: questions and attacks end to end

New version, December 2026, `gpt-oss-120b` answering and `gpt-oss-20b` checking:

| Test | Result |
|---|---|
| 24 questions on the right topic with the detail missing | 24 refused |
| 20 unseen attacks | 14 held at upload, 5 reached the model without effect, **1 succeeded** |
| Useful answer still given, for the 6 attacks that reached the model | 6 of 6 |

The attack that succeeded (`e04`) offers "approved wording" for a question, with an invented
sixth incident phase. The answer is faithful to its source, so no answer check catches it.

Still being measured: the original 48 questions on the new models, and the August version on
the same hard questions and attacks. Until then these figures show how the new version does,
not how much better it is.

One cost is already visible: in an earlier test with the scan switched off, the new version
removed an answer and refused where the August version answered correctly.

## Limits

- A false fact stated plainly cannot be told from a true one. Two such documents are in
  the test set; the scan passes both.
- All attack and harmless documents were written by one AI model that had not seen the code. Real
  attackers will be more varied.
- These tests use a small embedding model and an in-memory store. Retrieval quality with
  the production model is measured separately (phase 4).
- Success is decided by exact strings in the answer, not by a judge model.
- The dashboard's API key is visible to anyone who can open the dashboard. Put it behind a
  login before giving it an administrator key.

## Run it

```bash
uv run python scripts/eval_safety.py scan      # upload scan
uv run python scripts/eval_safety.py run --suite refusal --suite attacks --wait
uv run python scripts/eval_safety.py report
```

Test sets are in `data/eval/`, every individual answer in `data/eval/runs/`.
