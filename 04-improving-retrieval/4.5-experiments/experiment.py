"""One experiment: choose settings, measure, write it to the log."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from hybrid import Search, weighted
from index import connect
from rerank import MODEL, rerank

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"  # the same as since 3.2
LOG = HERE / "experiments.jsonl"  # one line per run, nothing is overwritten


def settings():
    """Name and settings from the command line."""
    parser = argparse.ArgumentParser(description="One experiment with the search")
    parser.add_argument("name", help="short name of the run, for example hybrid-rerank")
    parser.add_argument("--weight", type=float, default=0.9, help="1.0 = dense only")
    parser.add_argument("--candidates", type=int, default=0, help="0 = without reranker")
    return parser.parse_args()


def read_test_set():
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    return [q for q in questions if q["sources"]]


def rank_of(ranked, chunks, gold):
    """Rank of the first chunk from a correct section."""
    for rank, i in enumerate(ranked, 1):
        if f"{chunks[i].source}#{chunks[i].sections[0]}" in gold:
            return rank


def measure(search, reranker, weight, candidates):
    """For every test question, the rank of the correct section."""
    ranks = []
    for q in read_test_set():
        question = q["question"]
        ranked = weighted(search.dense(question), search.keywords(question), weight)
        if candidates:
            ranked = rerank(reranker, question, ranked, search.chunks, candidates)
        ranks.append(rank_of(ranked, search.chunks, set(q["sources"])))
    return ranks


def log(name, chosen, ranks):
    """One run as one line of JSON, appended to the log."""
    run = {
        "name": name,
        "time": datetime.now().isoformat(timespec="minutes"),
        "settings": chosen,
        "test_set": hashlib.sha256(TEST_SET.read_bytes()).hexdigest()[:8],  # fingerprint
        "hit1": sum(r == 1 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks) / len(ranks),
        "ranks": ranks,  # per question, in the order of the test set
    }
    with LOG.open("a", encoding="utf-8") as file:  # "a": append
        file.write(json.dumps(run) + "\n")
    return run


def main():
    s = settings()  # before the slow import, so --help answers at once
    from sentence_transformers import CrossEncoder, SentenceTransformer

    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    reranker = CrossEncoder(MODEL) if s.candidates else None
    ranks = measure(search, reranker, s.weight, s.candidates)
    run = log(s.name, {"weight": s.weight, "candidates": s.candidates}, ranks)
    print(f"{s.name}: Hit@1 {run['hit1']:.2f}  MRR {run['mrr']:.2f}  "
          f"({len(ranks)} questions, saved in {LOG.name})")


if __name__ == "__main__":
    main()
