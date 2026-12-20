"""Solution 3.1: warn when a rephrased question takes too many words from its source."""
import json
import re
import sys
from pathlib import Path

from load import whole_sections

LIMIT = 0.6  # share of copied words from which we warn


def words(text):
    """Words of four letters or more, lower case; "I" or "the" do not count."""
    return {w.casefold() for w in re.findall(r"\w{4,}", text)}


def copied(question, source_text):
    """Share of the words in the question that are also in the source (0 to 1)."""
    in_question = words(question)
    if not in_question:
        return 0.0
    return len(in_question & words(source_text)) / len(in_question)


def warning(entry, sections):
    if entry["kind"] != "rephrased":
        return None
    text = " ".join(sections.get(s, "") for s in entry["sources"])
    share = copied(entry["question"], text)
    if share > LIMIT:
        return f"rephrased, but {share:.0%} of the words are in the source"
    return None


def main():
    file = Path(sys.argv[1] if len(sys.argv) > 1 else "test_set.jsonl")
    sections = whole_sections()
    lines = file.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    for n, entry in enumerate(entries, 1):
        if text := warning(entry, sections):
            print(f"Line {n}: {text}\n  {entry['question']}")


if __name__ == "__main__":
    main()
