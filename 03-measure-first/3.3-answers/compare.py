"""Compares two judge runs over the same answers: means, judgements that changed."""
import json
import sys
from pathlib import Path


def read(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: uv run python compare.py old.jsonl new.jsonl")
    old, new = read(sys.argv[1]), read(sys.argv[2])
    for name, run in (("old", old), ("new", new)):
        c = sum(e["correct"] for e in run) / len(run)
        k = sum(e["complete"] for e in run) / len(run)
        print(f"{name}: correct {c:.2f}  complete {k:.2f}")

    better, worse = [], []
    for n, (o, w) in enumerate(zip(old, new), 1):
        diff = (w["correct"] + w["complete"]) - (o["correct"] + o["complete"])
        if diff:
            (better if diff > 0 else worse).append(n)
    print(f"better: {len(better)}  worse: {len(worse)}  "
          f"same: {len(old) - len(better) - len(worse)}")
    print("better at no.", *better)
    print("worse at no.", *worse)


if __name__ == "__main__":
    main()
