"""Sample solution 2.4: show only the cited sources, with their original number."""
import re


def cited(answer, sources):
    brackets = re.findall(r"\[([\d,\s]+)\]", answer)
    numbers = {int(n) for b in brackets for n in re.findall(r"\d+", b)}
    return [(n, s) for n, s in enumerate(sources, 1) if n in numbers]


if __name__ == "__main__":
    print(cited("30 days [1].", ["leave.md", "work.md"]))
