# Test Q&A record — 4 sample PDFs, real run output

Paste this file into a proposal attachment if you want to show behaviour without a video.
Every row below was produced by running the app against the sample PDFs — nothing in the table is hand-written.

## Run mode (read this first — it explains the wording of the answers)

| | |
|---|---|
| Corpus | `samples/documents/` — 4 PDFs, 8 chunks |
| Retrieval | real: vectors → cosine Top-K → score floor → lexical gate → citation resolution |
| Generation | **extractive fallback** (`LLM_PROVIDER=mock`) — this machine has no API key, so answers are sentences quoted from the retrieved chunks instead of model-written prose |
| Why it still matters | retrieval quality, page attribution and refusal behaviour are the parts worth auditing, and those are real. With a real key (`openai` / `deepseek` / `ark`) the same hits are passed to the model and the wording becomes fluent prose. Nothing else in the pipeline changes. |

```
INDEX  4 documents / 8 chunks / persisted local index
MODE   LLM_PROVIDER=mock  EMBED_PROVIDER=hash  (offline, no key)
```

## Questions

| # | Question | Refused | Retrieved sources (the `[n]` targets) | Answer |
|---|---|---|---|---|
| 1 | What is the battery life per charge? | no | [1] Aurora-X200-Product-Manual.pdf p.2<br>[2] Aurora-X200-Product-Manual.pdf p.4<br>[3] Aurora-X200-Product-Manual.pdf p.3 | (offline extractive mode) Battery life up to 18 hours of continuous scanning [1] |
| 2 | What does error E-204 mean and how do I fix it? | no | [1] Field-Service-Bulletin-FSB-2024-07.pdf p.1<br>[2] Aurora-X200-Product-Manual.pdf p.4<br>[3] Field-Service-Bulletin-FSB-2024-07.pdf p.2 | (offline extractive mode) Subject: spurious E-204 errors during cold start E-204 Optical module out of alignment. Power off, reseat the ribbon cable, [1][2] |
| 3 | How often should the air filter be replaced? | no | [1] Aurora-X200-Product-Manual.pdf p.3 | (offline extractive mode) Air filter Replace the air filter every 500 operating hours or every 6 months, [1] |
| 4 | 这台设备的保修期是多久？ | no | [1] Aurora-X200-Quick-Guide-zh.pdf p.1 | (offline extractive mode) 整机保修期为 24 个月，自发票注明的交付日期起算。 [1] |
| 5 | *(follow-up)* And what about its charging time? | no | [1] Aurora-X200-Product-Manual.pdf p.2<br>[2] Aurora-X200-Product-Manual.pdf p.4<br>[3] Aurora-X200-Product-Manual.pdf p.3<br>[4] Aurora-X200-Warranty-Terms.pdf p.1 | (offline extractive mode) Charging time 2.5 hours via USB-C PD 30 W [1] |
| 6 | What is the capital of France? | **yes** | — | I couldn't find anything about this in the uploaded documents. The answer is not in the current knowledge base. |

The source column lists every chunk the retriever passed in, and the extractive answer quotes at most two of them —
an `[n]` that does not appear in the answer text is a retrieved candidate, not a fabricated reference.

Raw cosine scores of the retrieved chunks, one per source listed above: 0.186 / 0.085 / 0.078 / 0.091 / 0.091 / 0.082 / 0.251 / 0.070 / 0.246 / 0.074 / 0.068 / 0.067.
They look low because the offline hash embedder is a lexical stand-in for a real embedding model;
with `EMBED_PROVIDER=openai` the same pairs score roughly 0.4–0.7. The score floor is set per provider for exactly this reason.

## What this run demonstrates

1. **Page-level attribution holds.** Every citation is a `(file, page)` pair produced at extraction time, so a reviewer can jump to the exact page.
2. **Cross-document answers.** Question 2 lands on the error table of the manual *and* the matching field service bulletin, which is a different PDF.
3. **Cross-language retrieval.** A Chinese question against a Chinese document in the same index as English documents resolves to the right page.
4. **Follow-ups keep context.** Question 5 has no noun of its own ("its" refers to the device); the previous turn is folded into the retrieval query, so it lands on the charging spec instead of drifting.
5. **Out-of-scope questions are refused before the model is called.** There is no path for the model to invent an answer.

## Reproduce it

```bash
pip install -r requirements.txt
# offline, no key:
#   LLM_PROVIDER=mock  EMBED_PROVIDER=hash
python make_samples.py      # regenerates the 4 sample PDFs
python ingest.py            # build the index (prints files / pages / chunks)
python ask.py "What is the battery life per charge?"
python smoke_test.py        # 15 self-checks, prints OK / FAIL per item
```

## Honest limits of this record

- Answers are extractive: they quote the retrieved sentence instead of paraphrasing it. A real key replaces the wording, not the retrieval.
- The corpus is synthetic (a fictional "Aurora X200" device) so this file can be published. The same pipeline was also run on three real bilingual engineering documents (103 pages, 317 chunks) — see the validation section of `README.md`.
