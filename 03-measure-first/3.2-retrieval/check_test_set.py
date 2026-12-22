"""Checks a test set: do the sources exist, are the keywords in them, is the kind valid?"""
import json
import sys
from collections import Counter
from pathlib import Path

from load import whole_sections

KINDS = {"direct", "rephrased", "identifier", "multiple", "missing", "everyday"}


def problems(entry, sections):
    kind, sources = entry["kind"], entry["sources"]
    if kind not in KINDS:
        yield f"unknown kind {kind!r}"
    if kind == "missing":
        if sources:
            yield "kind 'missing', but sources given"
        return
    if not sources:
        yield "no source given"
    if kind == "multiple" and len(sources) < 2:
        yield "kind 'multiple', but only one source"
    for section_id in sources:
        if section_id not in sections:
            yield f"source does not exist: {section_id}"
    text = " ".join(sections.get(s, "") for s in sources).casefold()
    for word in entry["keywords"]:
        if word.casefold() not in text:
            yield f"keyword is not in the source: {word!r}"


def main():
    file = Path(sys.argv[1] if len(sys.argv) > 1 else "test_set.jsonl")
    sections = whole_sections()
    entries = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()
               if line.strip()]

    errors = 0
    for n, entry in enumerate(entries, 1):
        for p in problems(entry, sections):
            print(f"Line {n}: {p}")
            errors += 1
    counts = Counter(e["question"] for e in entries)
    duplicates = [q for q, count in counts.items() if count > 1]
    for question in duplicates:
        print(f"Duplicate: {question}")

    found = errors + len(duplicates)
    print(f"\n{len(entries)} questions, {found} problem{'' if found == 1 else 's'}")
    for kind, count in sorted(Counter(e["kind"] for e in entries).items()):
        print(f"  {kind:<13} {count}")
    found = {s for e in entries for s in e["sources"]}
    print(f"Covered: {len(found)} of {len(sections)} sections")


if __name__ == "__main__":
    main()
