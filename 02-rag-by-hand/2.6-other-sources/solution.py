# /// script
# requires-python = ">=3.12"
# dependencies = ["pypdf==7.3.1", "python-docx==1.2.0", "beautifulsoup4==4.15.0",
#                 "pandas==3.1.2", "httpx==0.29.0", "numpy==2.5.5"]
# ///
"""Sample solution for exercise 2.6: finding sections that are nearly the same.

Usage in this folder: uv run solution.py
"""
import itertools
from difflib import SequenceMatcher

from sources import EXAMPLES, load_all, website


def similarity(a, b):
    """0 to 1: how much of the two texts matches; upper and lower case do not count."""
    # autojunk=False: otherwise SequenceMatcher skips frequent characters in long texts
    return SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


def nearly_equal(a, b, threshold):
    return similarity(a, b) >= threshold


def near_duplicates(sections, threshold):
    """All pairs at or above the threshold as (similarity, a, b), most similar first."""
    pairs = [(similarity(a.text, b.text), a, b)
             for a, b in itertools.combinations(sections, 2)]
    return sorted((p for p in pairs if p[0] >= threshold), key=lambda p: -p[0])


if __name__ == "__main__":
    with website(EXAMPLES / "web") as base:
        sections = load_all(base)
    for threshold in (0.9, 0.85, 0.7):
        print(f"Threshold {threshold}:")
        for score, a, b in near_duplicates(sections, threshold):
            first, second = a.source.rsplit("/", 1)[-1], b.source.rsplit("/", 1)[-1]
            print(f"   {score:.2f}  {a.title} ({first}) · {b.title} ({second})")
