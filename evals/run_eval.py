"""Score the search script (../Code) on 100 labelled questions.

    python evals/run_eval.py                           full run, train + validation
    python evals/run_eval.py --set RERANK_K=100        try a setting without editing Code
    python evals/run_eval.py --note "bigger reranker"  label the run in the history

See evals/README.md for how to use the scorecard.
"""

import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import time
import types
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "Code"
RESULTS = HERE / "results"
HISTORY = RESULTS / "runs.csv"

TOP_K = 10
FINAL = "Final (your full pipeline)"
RANKING = ["Recall@10", "nDCG@10", "MRR@10"]     # scored on the top 10
SHOWN = ["Precision", "F1"]                      # scored on the results the search shows
METRICS = SHOWN + RANKING
LATENCY = "p95 seconds"

# The bar. Latency is in seconds per question.
TARGET = {
    "Precision": 0.75,
    "F1": 0.80,
    "Recall@10": 0.90,
    "nDCG@10": 0.90,
    "MRR@10": 0.95,
}
TARGET_LATENCY = 1.0

# A product ranked below this by both BM25 and semantic search counts as "not found".
CANDIDATE_DEPTH = 100


# ------------------------------------------------------------------ metrics

def calculate_metrics(results, relevant_products):

    top_results = results[:TOP_K]

    relevance = [
        1 if int(idx) in relevant_products else 0
        for idx in top_results
    ]

    relevant_retrieved = sum(relevance)

    precision = relevant_retrieved / TOP_K

    recall = (
        relevant_retrieved / len(relevant_products)
        if relevant_products else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    dcg = sum(
        rel / np.log2(rank + 2)
        for rank, rel in enumerate(relevance)
    )

    ideal_relevance = [
        1
    ] * min(TOP_K, len(relevant_products))

    idcg = sum(
        rel / np.log2(rank + 2)
        for rank, rel in enumerate(ideal_relevance)
    )

    ndcg = dcg / idcg if idcg > 0 else 0

    mrr = 0

    for rank, rel in enumerate(relevance):

        if rel == 1:
            mrr = 1 / (rank + 1)
            break

    return precision, recall, f1, ndcg, mrr


def ranking_metrics(results, gold):
    _, recall, _, ndcg, mrr = calculate_metrics(results, gold)
    return dict(zip(RANKING, (recall, ndcg, mrr)))


def shown_metrics(shown, gold):
    """Precision and F1 of the shown list, divided by its own length instead of 10."""
    right = len(set(shown) & gold)
    if right == 0:
        return dict.fromkeys(SHOWN, 0.0)
    precision, recall = right / len(shown), right / len(gold)
    return dict(zip(SHOWN, (precision, 2 * precision * recall / (precision + recall))))


# ------------------------------------------------------- loading the script

def parse_overrides(pairs):
    overrides = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep:
            sys.exit(f"--set needs NAME=VALUE, got: {pair}")
        try:
            overrides[name.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[name.strip()] = value
    return overrides


def load_script(overrides):
    """Run Code as it is, replacing only the settings named in overrides."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    settings = defaultdict(list)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id.isupper():
                settings[node.targets[0].id].append(node)

    for name, value in overrides.items():
        if name not in settings:
            sys.exit(f"Code has no setting called {name}. Settings: {', '.join(settings)}")
        for node in settings[name]:
            node.value = ast.copy_location(ast.Constant(value), node.value)

    path = settings["DATASET_PATH"][0].value if "DATASET_PATH" in settings else None
    if isinstance(path, ast.Constant) and not Path(path.value).exists():
        sys.exit(f"Dataset not found: {path.value}\nPass its location with --dataset PATH")

    os.chdir(ROOT)  # the script keeps product_embeddings.npy in the working folder
    script = types.ModuleType("search_script")
    script.__file__ = str(SCRIPT)
    exec(compile(tree, str(SCRIPT), "exec"), script.__dict__)
    return script


def check_products(script, questions):
    """The answers are product numbers, so the product list must not have moved."""
    products = script.descriptions
    for q in questions:
        for item in q["relevant"]:
            i = item["product_id"]
            text = products[i] if i < len(products) else ""
            if hashlib.sha1(text.encode("utf-8")).hexdigest()[:10] != item["check"]:
                sys.exit(
                    f"Product {i} is not the one the answers were written for "
                    f"({item['title'][:50]}...).\nKeep `descriptions` as the original "
                    "product list, in the original order. Put cleaned text or chunks "
                    "in a new variable and return the original product number."
                )


def warn_if_embeddings_are_stale(script):
    if not all(hasattr(script, n) for n in ("embeddings", "embedding_model")):
        return
    if len(script.embeddings) != len(script.descriptions):
        return
    rows = list(range(0, len(script.descriptions), len(script.descriptions) // 8))
    fresh = script.embedding_model.encode(
        [script.descriptions[i] for i in rows], normalize_embeddings=True
    )
    if fresh.shape[1] != script.embeddings.shape[1] or np.median(
        np.sum(fresh * script.embeddings[rows], axis=1)
    ) < 0.98:
        print(
            "\nWARNING: product_embeddings.npy was not made by the current EMBEDDING_MODEL"
            "\nfrom the raw descriptions. If you changed the model, delete that file and run"
            "\nagain. If you embed different text on purpose, ignore this."
        )


# ---------------------------------------------------------------- searching

def rank_all(script, question):
    """Return {system: ranked products}, products shown, systems with repeats, and seconds."""
    start = time.perf_counter()
    shown = None
    bm25 = script.keyword_search(question)
    semantic = script.semantic_search(question)
    weighted = script.weighted_rrf(bm25, semantic)
    if hasattr(script, "search"):
        start = time.perf_counter()
        final = script.search(question)
        if isinstance(final, tuple):
            final, shown = final
    else:
        final = script.crossencoder_rerank(question, weighted)
    seconds = time.perf_counter() - start

    standard = defaultdict(float)
    for ranking in (bm25, semantic):
        for rank, idx in enumerate(ranking):
            standard[idx] += 1 / (script.RRF_K + rank + 1)

    ranked = {
        "BM25": bm25,
        "Semantic": semantic,
        "Standard RRF": sorted(standard, key=standard.get, reverse=True),
        "Weighted RRF": weighted,
        FINAL: final,
    }
    # A product counts once, at its best position, however often a system returns it.
    unique = {name: list(dict.fromkeys(map(int, r))) for name, r in ranked.items()}
    repeats = [name for name in ranked if len(unique[name]) != len(ranked[name])]
    shown = unique[FINAL][:TOP_K] if shown is None else list(dict.fromkeys(map(int, shown)))
    if len(shown) > TOP_K:
        sys.exit(f"search() chose {len(shown)} products to show. The most it can show is {TOP_K}.")
    return unique, shown, repeats, seconds


def where_lost(ranked, product):
    """Name the first stage to blame for a right answer missing from the final top 10."""
    if product in ranked["Weighted RRF"][:TOP_K]:
        return "reranker dropped it"
    if product in ranked["BM25"][:TOP_K] or product in ranked["Semantic"][:TOP_K]:
        return "fusion dropped it"
    if (product in ranked["BM25"][:CANDIDATE_DEPTH]
            or product in ranked["Semantic"][:CANDIDATE_DEPTH]):
        return "found, ranked too low"
    return "never found"


def evaluate(script, questions):
    rows, repeated = [], Counter()
    with contextlib.redirect_stderr(io.StringIO()):
        rank_all(script, "warm up")
    began = time.perf_counter()
    for n, q in enumerate(questions, start=1):
        # The script draws a progress bar for every question; keep the screen readable.
        with contextlib.redirect_stderr(io.StringIO()):
            ranked, shown, repeats, seconds = rank_all(script, q["question"])
        repeated.update(repeats)
        gold = {item["product_id"] for item in q["relevant"]}
        top = ranked[FINAL][:TOP_K]
        missed = [i for i in sorted(gold) if i not in top]
        if len(gold) - len(missed) == TOP_K:
            missed = []  # the top 10 is already full of right answers
        rows.append({
            **{k: q[k] for k in ("id", "split", "type", "question")},
            "scores": {s: ranking_metrics(r, gold) for s, r in ranked.items()},
            "best": {**ranking_metrics(sorted(gold), gold), **shown_metrics(sorted(gold)[:TOP_K], gold)},
            "seconds": seconds,
            "top": top,
            "shown": shown,
            "missed": missed,
            "lost": Counter(where_lost(ranked, i) for i in missed),
        })
        rows[-1]["scores"][FINAL].update(shown_metrics(shown, gold))
        if n % 10 == 0 or n == len(questions):
            left = (time.perf_counter() - began) / n * (len(questions) - n)
            print(f"  {n}/{len(questions)} questions, about {left / 60:.1f} min left", flush=True)
    for name, count in repeated.items():
        print(f"\nWARNING: {name} returned the same product more than once on {count} of "
              f"{len(questions)} questions.\nA search should list each product once. Print its "
              "results for one question and look at them.")
    return rows


# ---------------------------------------------------------------- reporting

def average(rows, system, metric):
    return float(np.mean([r["scores"][system][metric] for r in rows]))


def summarise(rows):
    summary = {m: average(rows, FINAL, m) for m in METRICS}
    summary[LATENCY] = float(np.percentile([r["seconds"] for r in rows], 95))
    return summary


def last_run(split):
    if not HISTORY.exists():
        return {}
    with HISTORY.open(encoding="utf-8", newline="") as f:
        runs = [r for r in csv.DictReader(f) if r["split"] == split]
    return {m: float(runs[-1][m]) for m in METRICS + [LATENCY]} if runs else {}


def print_scorecard(split, rows, baseline):
    now, last = summarise(rows), last_run(split)
    start = baseline.get(split, {})
    cell = lambda scores, m: f"{scores[m]:8.3f}" if m in scores else f"{'-':>8}"
    met = 0
    print(f"\n{split.upper()} ({len(rows)} questions)")
    print(f"  {'Metric':<14}{'Start':>8}{'Last':>8}{'NOW':>8}{'TARGET':>9}{'To go':>9}{'Perfect':>9}")
    for m in METRICS:
        best = float(np.mean([r["best"][m] for r in rows]))
        target = TARGET[m]
        ok = now[m] >= target
        met += ok
        togo = "met" if ok else f"+{target - now[m]:.3f}"
        print(f"  {m:<14}{cell(start, m)}{cell(last, m)}{cell(now, m)}{target:>9.3f}{togo:>9}{best:>9.3f}")
    ok = now[LATENCY] <= TARGET_LATENCY
    met += ok
    togo = "met" if ok else f"-{now[LATENCY] - TARGET_LATENCY:.2f}"
    print(f"  {LATENCY:<14}{cell(start, LATENCY)}{cell(last, LATENCY)}{cell(now, LATENCY)}"
          f"{TARGET_LATENCY:>9.3f}{togo:>9}{'-':>9}")
    print(f"  Targets met: {met} of {len(METRICS) + 1}")
    print(f"  Results shown per question: {np.mean([len(r['shown']) for r in rows]):.1f} on average")
    return now


def print_diagnosis(rows, label):
    print(f"\nWHICH STAGE HELPS ({label})")
    print(f"  {'System':<30}{'nDCG@10':>9}{'Recall@10':>11}{'MRR@10':>9}")
    for system in rows[0]["scores"]:
        print(f"  {system:<30}{average(rows, system, 'nDCG@10'):>9.3f}"
              f"{average(rows, system, 'Recall@10'):>11.3f}{average(rows, system, 'MRR@10'):>9.3f}")

    print(f"\nWHERE RIGHT ANSWERS ARE LOST ({label})")
    lost = sum((r["lost"] for r in rows), Counter())
    for stage, count in lost.most_common():
        print(f"  {stage:<30}{count:>4} products")

    print(f"\nBY QUESTION TYPE ({label}, weakest first)")
    types_ = defaultdict(list)
    for r in rows:
        types_[r["type"]].append(r)
    for name, group in sorted(types_.items(), key=lambda kv: average(kv[1], FINAL, "nDCG@10")):
        print(f"  {name:<30}nDCG {average(group, FINAL, 'nDCG@10'):.3f}"
              f"   Recall {average(group, FINAL, 'Recall@10'):.3f}"
              f"   Precision {average(group, FINAL, 'Precision'):.3f}")

    print(f"\nWEAKEST QUESTIONS ({label})")
    for r in sorted(rows, key=lambda r: r["scores"][FINAL]["nDCG@10"])[:12]:
        cause = ", ".join(f"{stage} x{n}" for stage, n in r["lost"].most_common()) or "right answers ranked low"
        print(f"  {r['id']}  {r['scores'][FINAL]['nDCG@10']:.2f}  {r['question'][:60]}")
        print(f"              {cause}")


def save(rows, summaries, args):
    RESULTS.mkdir(exist_ok=True)
    fields = ["time", "split", *METRICS, LATENCY, "settings", "note"]
    new = not HISTORY.exists()
    with HISTORY.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        if new:
            writer.writeheader()
        for split, scores in summaries.items():
            writer.writerow({
                "time": datetime.now().isoformat(timespec="seconds"), "split": split,
                **{k: round(v, 4) for k, v in scores.items()},
                "settings": " ".join(args.set), "note": args.note,
            })
    with (RESULTS / "last_run.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "type", "question", *METRICS, "seconds", "top_10", "shown", "missed", "why"])
        for r in rows:
            if r["split"] == "validation" and not args.show_validation:
                continue
            writer.writerow([
                r["id"], r["split"], r["type"], r["question"],
                *(round(r["scores"][FINAL][m], 4) for m in METRICS), round(r["seconds"], 3),
                " ".join(map(str, r["top"])), " ".join(map(str, r["shown"])),
                " ".join(map(str, r["missed"])),
                "; ".join(f"{k} x{v}" for k, v in r["lost"].items()),
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="path to ecommerceDataset.csv, if not the one set in Code")
    parser.add_argument("--split", choices=["all", "train", "validation"], default="all")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a setting in Code for this run; repeatable")
    parser.add_argument("--note", default="", help="what you changed, saved with the scores")
    parser.add_argument("--show-validation", action="store_true",
                        help="for mentors: also diagnose the validation questions")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    if args.dataset:
        overrides["DATASET_PATH"] = str(Path(args.dataset).expanduser().resolve())

    with (HERE / "questions.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    baseline = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))

    script = load_script(overrides)
    check_products(script, questions)
    warn_if_embeddings_are_stale(script)

    print(f"\nScoring {len(questions)} questions...")
    rows = evaluate(script, questions)

    print("\n" + "=" * 72)
    print("SCORECARD   " + (f"[{' '.join(args.set)}]" if args.set else "[settings as in Code]"))
    print("=" * 72)
    summaries = {}
    for split in ("train", "validation"):
        group = [r for r in rows if r["split"] == split]
        if group:
            summaries[split] = print_scorecard(split, group, baseline)
    train = [r for r in rows if r["split"] == "train"]
    if train:
        print_diagnosis(train, "train")
    if args.show_validation and len(rows) > len(train):
        print_diagnosis([r for r in rows if r["split"] == "validation"], "validation")

    save(rows, summaries, args)
    print(f"\nEvery question: {RESULTS / 'last_run.csv'}\nEvery run:      {HISTORY}")


if __name__ == "__main__":
    main()
