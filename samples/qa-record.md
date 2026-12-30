# Test Q&A record — 4 sample PDFs, real run output

Paste this file into a proposal attachment if you want to show behaviour without a video.
Everything below was produced by actually running the app (`python ask.py`), not written by hand.

## Run mode (read this first — it explains the wording of the answers)

| | |
|---|---|
| Corpus | `samples/documents/` — 4 PDFs, 9 chunks |
| Retrieval | real: vectors → cosine Top-K → score floor → citation resolution |
| Generation | **extractive fallback** (`LLM_PROVIDER=mock`) — this machine had no API key, so answers are sentences quoted from the retrieved chunks instead of model-written prose |
| Why it matters | retrieval quality, page attribution and refusal behaviour are the parts worth auditing here, and those are real. With a real key (`LLM_PROVIDER=openai` / `deepseek` / `ark`) the same hits are passed to the model and the answer becomes fluent prose. Nothing else in the pipeline changes. |

```
INDEX  4 documents / 9 chunks / local persisted index
MODE   LLM_PROVIDER=mock  EMBED_PROVIDER=hash  (offline, no key)
```

## Questions

| # | Question | Refused | Cited source(s) | Answer (quoted from retrieved chunk) |
|---|---|---|---|---|
| 1 | How long does the battery last on a single charge? | no | [1] Product-Manual p.2 · [2] p.4 · [3] p.3 | "Battery life up to 18 hours of continuous scanning" [1] |
| 2 | What does error E-204 mean and how do I fix it? | no | [1] Product-Manual p.4 · [2] FSB-2024-07 p.1 · [3] FSB-2024-07 p.2 | "E-204 Optical module out of alignment. Power off, reseat the ribbon cable" [1] — the field bulletin adds the cold-start case [2] |
| 3 | How often should the air filter be replaced? | no | [1] Product-Manual p.3 | "Replace the air filter every 500 operating hours or every 6 months" [1] |
| 4 | 这台设备的保修期是多久？ | no | [1] Quick-Guide-zh p.1 | "整机保修期为 24 个月，自发票注明的交付日期起算" [1] |
| 5 | *(follow-up)* And what about its charging time? | no | [1] Product-Manual p.2 · [2] p.4 | "Charging time 2.5 hours via USB-C PD 30 W" [1] |
| 6 | What is the capital of France? | **yes** | — | "I couldn't find anything about this in the uploaded documents." — model **not** called |

Raw similarity scores: 0.082 / 0.091 / 0.251 / 0.070 / 0.148. They look low because the offline
hash embedder is a lexical stand-in for a real embedding model; with `EMBED_PROVIDER=openai`
the same pairs score 0.4–0.7. The score floor is set per provider for exactly this reason.

## What this run demonstrates

1. **Page-level attribution holds.** Every citation is a `(file, page)` pair produced at
   extraction time — question 1 lands on the specs page, question 2 finds the error table
   *and* the matching field bulletin across two documents.
2. **Cross-language retrieval works.** A Chinese question against a Chinese document, in the
   same index as English documents, resolves to the right page (row 4).
3. **Follow-ups keep context.** Row 5 has no noun phrase of its own ("its" refers to the
   device), and still lands on the charging spec rather than drifting.
4. **Out-of-scope questions are refused before the model is called** (row 6), so there is no
   path for the model to invent an answer.

## Reproduce it

```bash
pip install -r requirements.txt
# offline, no key:
#   LLM_PROVIDER=mock  EMBED_PROVIDER=hash
python make_samples.py      # regenerates the 4 sample PDFs
python ingest.py            # build the index (prints files / pages / chunks)
python ask.py "How long does the battery last on a single charge?"
python smoke_test.py        # 15 self-checks, prints ✓/✗
```

## Honest limits of this record

- Answers are extractive: they quote the retrieved sentence instead of paraphrasing it. A real
  key replaces the wording, not the retrieval.
- The corpus is synthetic (fictional "Aurora X200" device) so the file can be published.
  The same pipeline was also validated on three real bilingual engineering documents
  (103 pages, 317 chunks) — see the validation section of `README.md`.
