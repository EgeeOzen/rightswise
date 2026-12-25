# Rightswise

Ask a question about UK visas or work rights and get a short answer that is copied from an
official GOV.UK page, with a link to the page it came from. When the pages do not cover a
question, Rightswise says so instead of guessing.

![Rightswise screenshot](docs/screenshot.png)

This is a personal project I built to practise retrieval, evaluation and a small web service end
to end. **It is not legal advice, and it is not always right** (see the results below).
Always check the linked GOV.UK page.

## What it covers

Fifteen GOV.UK pages (Open Government Licence v3.0), fetched on 18 December 2026 with
`scripts/fetch_docs.py`:

- Visas: Student visa, Graduate visa, Skilled Worker visa, healthcare surcharge, proving your
  immigration status (eVisa share code), proving your right to work
- Work rights and tax: Income Tax rates, National Minimum Wage rates, holiday entitlement,
  Statutory Sick Pay, workplace pensions, redundancy rights, National Insurance,
  working for yourself, Self Assessment

Some questions people really ask are not on these pages, for example the weekly hours a Student
visa holder may work. For a few such topics (seven small entries in `data/known_gaps.json`) the
app says what the pages do say and links to GOV.UK, instead of answering with the wrong rule.

## How it works

1. **Chunking** (`chunking.py`): each page is split into passages of up to 110 words, cut on
   line boundaries so lists and table rows stay together. 474 chunks in total.
2. **Routing** (`topics.py`): simple keyword rules find which pages a question is about
   (for example Graduate visa or Statutory Sick Pay) and restrict the search to them. A question
   that says "visa" without naming one gets a "which visa?" reply.
3. **Retrieval** (`retrieval.py`): three retrievers that I compare in the evaluation:
   BM25 written from scratch, dense search with `BAAI/bge-small-en-v1.5` embeddings
   (via `fastembed`), and a hybrid of both using Reciprocal Rank Fusion.
4. **Answer selection** (`passages.py`, `answering.py`): the best passage is copied from the page
   together with the heading of its list, so "You cannot: be self-employed" is never shown as
   just "be self-employed". Nothing is generated, so nothing can be invented, but the wrong
   passage can still be picked.
5. **Dates** (`dates.py`): for conditions such as "if you apply on or before 31 December 2026"
   the answer adds a note with today's date and which condition applies. Rate tables show the row
   in force today, with its period label.
6. **Abstention** (`answering.py`, `queryprep.py`): a score based on how many of the question's
   rare words appear in the chosen passage. Below 0.5 the app refuses. A small abbreviation and
   synonym list (SSP, NMW, CoS, ...) and typo matching with `difflib` help short queries.
7. **Web app** (`app.py`): FastAPI with `POST /ask` and one HTML page. Each source shows the date
   its page was fetched.

## Results

I wrote two question sets by hand. Each question points at the sentence in the pages that
answers it, and a test checks that those sentences exist.

- **Development set** (`eval/qa_set.jsonl`, 38 questions: 30 answerable, 8 not). I looked at it
  while building and chose the 0.5 threshold on it, so **its numbers are too optimistic**.
- **Frozen test set** (`eval/heldout_set.jsonl`, 55 questions: 40 answerable, 15 not). Written
  from the pages without running the system, and not used for tuning. It was run once per method
  by a separate check, with default settings.

| Hybrid retrieval, default threshold | Dev set | Frozen test set |
|---|---|---|
| Correct answer | 0.90 | **0.45** |
| Wrongly refused (answer was in the pages) | 0.03 | 0.35 |
| Wrong answer | 0.07 | 0.20 |
| Refused when the pages do not cover it | 1.00 | 0.80 |
| Right page in the top 4 (hit@4) | 0.93 | 0.93 |

On the frozen set, BM25 alone scored 0.43 correct. By difficulty: easy 0.55, medium 0.33,
hard 0.40. Questions unrelated to the topic were always refused (5 of 5), questions on related
topics that the pages do not cover were refused 4 of 5 times, and near-miss questions that share
words with the pages 3 of 5 times.

**What this tells me:** finding the right page works well (93% of the time the right passage is
among the top four). Choosing the right sentence from it, and deciding when to answer, is the weak
part: about **45% of unseen answerable questions are answered correctly**, and a third are
refused although the answer is on the page. The 0.90 on the development set is not the accuracy
of the system.

After that test I fixed the problems it found (a crash on impossible dates, a few wrong money
answers, slow first request). The frozen set has been seen by now, so a fair new number needs a
new test set. "Correct" means the answer contains the key facts listed for that question
(for example `£123.25`).

### Known limitations

- Roughly half of unseen questions get a correct answer; the system can give an off-target
  passage with confidence, for example for very short queries or when the best passage is a long
  list. Money, deadlines and permissions should always be checked on the linked page.
- Answers are copied passages, so they can be longer than needed or only partly answer the question.
  Generating a short answer with a language model could help but can also introduce mistakes.
- The scoring and routing rules are hand written for these fifteen pages and may not carry over
  to other topics.
- English only. Questions in other languages are refused.
- GOV.UK changes often and some facts depend on the tax year. Re-run `scripts/fetch_docs.py`
  to refresh the pages; each answer shows the fetch date.

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/EgeeOzen/rightswise.git
cd rightswise
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,dense]"
```

```bash
python -m pytest -q                              # tests
python scripts/ask.py "How long is the Graduate visa?" --method hybrid
python scripts/evaluate.py                       # development set; add --qa eval/heldout_set.jsonl for the test set
uvicorn rightswise.app:app --port 8000           # then open http://localhost:8000
```

The first run downloads the embedding model (about 70 MB). To skip it, install without `dense`
and start the app with `RIGHTSWISE_RETRIEVER=bm25`.

## Project layout

```
src/rightswise/   chunking, retrieval, topics, passages, answering, dates, queryprep,
                  knowngaps, app (FastAPI), static/ (the web page)
scripts/          fetch_docs, ask, evaluate, try_search, show_chunks
data/             docs/ (the GOV.UK pages as text), known_gaps.json
eval/             qa_set.jsonl (development), heldout_set.jsonl (frozen test)
tests/            pytest tests, run in CI on Python 3.10 to 3.13
```

## What I learned

_(to be written)_

## Licence and sources

Code: MIT, see `LICENSE`. Text in `data/docs` comes from GOV.UK and is used under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
