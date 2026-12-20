"""Shows single judgements readably: question, answer, reference, grades, reasoning."""
import json
import sys
import textwrap
from pathlib import Path

WIDTH = 86


def show(n, e):
    print(f"No. {n} ({e['kind']}): {e['question']}")
    for name, text in (("Answer", e["answer"]), ("Reference", e["reference_answer"])):
        print(textwrap.fill(text, WIDTH, initial_indent=f"  {name}: ",
                            subsequent_indent=" " * 13))
    print(f"  Judge: correct {e['correct']}, complete {e['complete']}, "
          f"keywords {e['keyword_share']:.0%}")
    print(textwrap.fill(e["reasoning"], WIDTH, initial_indent="  Reasoning: ",
                        subsequent_indent="  "))
    print()


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: uv run python show.py judgements.jsonl 27 62")
    entries = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    for n in map(int, sys.argv[2:]):  # number = line in the test set
        show(n, json.loads(entries[n - 1]))


if __name__ == "__main__":
    main()
