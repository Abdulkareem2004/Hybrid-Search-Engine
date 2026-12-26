# Scorecard for the hybrid search engine

100 shopping questions with checked answers. Run one command, see where the search
stands on each metric, change one thing, run it again.

## Setup

```
pip install numpy pandas bm25s sentence-transformers
```

You need `ecommerceDataset.csv`. It is not in this repo.

## Run it

From the repo folder:

```
python evals/run_eval.py --dataset "path/to/ecommerceDataset.csv"
```

Leave out `--dataset` if `DATASET_PATH` in `Code` is already right for your machine.

The script as written reranks all 27,781 products for every question, so a full run is
slow: about 10 minutes on an M4 Pro Mac, and longer on a laptop without a GPU. To rerank only
the first 100 candidates, which takes seconds:

```
python evals/run_eval.py --set RERANK_K=100 --note "rerank 100"
```

`--set` changes any setting in `Code` for one run without editing the file, and can be
repeated: `--set BM25_WEIGHT=0.3 --set SEMANTIC_WEIGHT=0.7`.

## Read the result

| Column | Meaning |
|---|---|
| Start | the script's score when this scorecard was added |
| Last | your previous run |
| NOW | this run |
| TARGET | the bar |
| To go | how far is left, or `met` |
| Perfect | the best score any search could get |

Perfect is below 1 for precision and F1 because most questions have fewer than 10 right
products, so some of the 10 places can never be filled correctly. The targets are 90% of
Perfect, and 95% for MRR. The last row is speed: 95 of 100 searches should finish within
1 second. It has no Start value because it depends on your computer.

Below the scores you get the stage that helps most, where right answers are lost, the
weakest question types and the weakest questions. `evals/results/last_run.csv` has every
question, and `evals/results/history.csv` has every run.

## Climb

1. Run it and pick the biggest loss you can explain.
2. Open 3 to 5 of those questions and look at what came back. Find the cause.
3. Write down what you expect one change to do.
4. Make that one change and run again with a `--note`.
5. Keep it if train went up and validation did not go down. Otherwise undo it.

## Rules

- **Tune on train (70 questions). Only check validation (30).** If train rises and
  validation does not, the change learned the questions, not the problem. The scorecard
  does not show which validation questions failed, on purpose.
- Do not edit `questions.jsonl` or write rules for single questions.
- Changed `EMBEDDING_MODEL` or the text you embed? Delete `product_embeddings.npy` first.
  The script only checks the file's shape, so it can reuse old vectors without telling you.
- Keep `descriptions` as the original list in the original order. Answers are positions in
  that list. Put cleaned text or chunks in a new variable and return the original position.
- To restructure the pipeline, add a function `search(query)` to `Code` that returns ranked
  product positions. The scorecard uses it for the final score if it exists. Keep
  `keyword_search`, `semantic_search` and `weighted_rrf`, which it uses for the diagnosis.

## The questions

There are 10 types with 10 questions each, 7 for train and 3 for validation: exact product,
brand, attributes, numbers, books by author, facts, described need, typos and Hinglish,
exclusions, and comparisons. No right product appears in both sets.

A product counts as right only if its own listing text shows that it meets everything the
question asks. Candidates came from keyword search, two embedding models and text rules over
the whole catalogue, and were then checked against the listing. A right product can still
have been missed; if you find one, report it with the question id.

`answer` is a written answer for each question. It is not scored yet. It is there for when
the project generates answers as well as finding products.
