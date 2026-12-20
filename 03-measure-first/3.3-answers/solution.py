"""Solution 3.3: compare your own hand grades with the grades of the judge."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def read(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main():
    hand = read(sys.argv[1] if len(sys.argv) > 1 else HERE / "solution-hand-grades.jsonl")
    judge = read(HERE / "example" / "judgements.jsonl")

    differences = []
    print(f"{'No.':>4} {'Hand':>7} {'Judge':>8}")
    for h in hand:
        j = judge[h["number"] - 1]  # number = line in the test set
        diff = max(abs(h["correct"] - j["correct"]), abs(h["complete"] - j["complete"]))
        mark = "  <- read" if diff >= 2 else ""
        print(f"{h['number']:>4} {h['correct']:>3} {h['complete']:>3} "
              f"{j['correct']:>4} {j['complete']:>3}{mark}")
        if diff >= 2:
            differences.append(h["number"])
    print(f"\nDifference of 2 or more: {len(differences)} of {len(hand)} "
          f"(no. {differences})")


if __name__ == "__main__":
    main()
