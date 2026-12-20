"""The 74 graded answers from lesson 3.3, prepared for the tools."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE.parent / "3.3-answers" / "example" / "judgements.jsonl"


def load(path=SOURCE):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [{"number": n, **json.loads(line)} for n, line in enumerate(lines, 1)]


def chunks(context):
    """The retrieved chunks as a list, without the header line "[1] file#Title"."""
    parts = re.split(r"\n\n(?=\[\d+\] )", context)
    return [part.split("\n", 1)[1] for part in parts]


def without_citations(answer):
    """Removes "[1]", "[2]": the numbers are for the users, not for the judge."""
    return re.sub(r"\s*\[\d+\]", "", answer)


def select(cases, numbers):
    """Without numbers all cases, otherwise only the ones given."""
    if not numbers:
        return cases
    by_number = {c["number"]: c for c in cases}
    missing = [n for n in numbers if int(n) not in by_number]
    if missing:
        sys.exit(f"These numbers do not exist: {' '.join(missing)}")
    return [by_number[int(n)] for n in numbers]
