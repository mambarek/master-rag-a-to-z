"""Shows single cases from answers.jsonl: question, new answer and evidence."""
import json
import sys
from pathlib import Path

from assistant import NOT_THERE

HERE = Path(__file__).parent


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "similar"
    lines = (HERE / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    for e in map(json.loads, lines):
        if e["kind"] == kind and e["new"] != NOT_THERE:
            print(e["question"])
            print(f"  Answer:   {e['new']}")
            for evidence in e["evidence"]:
                print(f"  Evidence: “{evidence}”")


if __name__ == "__main__":
    main()
