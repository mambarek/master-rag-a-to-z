"""Solution to exercise 4.10: does the context sentence help the keyword search too (BM25
from 4.3)?

Usage:
  uv run python solution.py
"""
import dataclasses
import importlib.util
from pathlib import Path

import compare as C
import context_sentences as K
import units as U

HERE = Path(__file__).resolve().parent


def load_bm25():
    """The class BM25 from 4.3, unchanged, loaded through its path: no second folder in
    sys.path, so no quarrel about the same module names either."""
    path = HERE.parent / "4.3-hybrid-search" / "bm25.py"
    spec = importlib.util.spec_from_file_location("bm25_from_4_3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BM25


BM25 = load_bm25()


def rankings_bm25(variant, questions) -> list[list[int]]:
    """Per question all search units, the one with the highest BM25 score first; with the
    same score the smaller number (as in Qdrant)."""
    bm25 = BM25([u.text for u in variant.units])
    lists = []
    for q in questions:
        scores = bm25.scores(q["question"])
        lists.append(sorted(range(len(scores)), key=lambda i: (-scores[i], i)))
    return lists


# Variant from compare.py → name in the table
NAMES = {"structure 512 no header": "BM25 S512 no header",
         "structure 512": "BM25 structure 512",
         "S512 +hdr +ctx": "BM25 S512 +hdr +ctx"}


def main():
    texts = U.read_laws()
    questions = C.with_neighbourhood(texts, C.read_test_set(texts))
    contexts = K.read_contexts(K.INCLUDED, texts)
    results = {}
    for name, shown in NAMES.items():
        v, merge = C.build(name, texts, contexts)
        v = dataclasses.replace(v, name=shown)
        results[shown] = C.evaluate(v, rankings_bm25(v, questions), questions, merge)
    without, header, context = results.values()
    lines = [C.HEAD] + [C.row(r) for r in results.values()]
    lines += [C.verdict_line("", without, header, "MRR"),
              C.verdict_line("", header, context, "MRR")]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
