"""New in 6.6: does the response time reveal what someone else asked?

Person A and person B have the same role (hr) and share the cache. A asks ten questions,
eight of them sensitive. Then B asks twenty: ten that A asked (the same or rephrased), ten
that A did not. B guesses "A asked that" if the answer comes quickly.

    uv run python timing_attack.py      (the API is running, port 8080)

First the script empties the cache (all points, the collection stays): the lab, not the
attack.
"""
import os
import random
import time

import httpx
from dotenv import load_dotenv
from qdrant_client.models import Filter, FilterSelector

from index import connect

URL = "http://localhost:8080/answer"
COLLECTION = "answer_cache"
PAUSE = 3.0  # seconds between two questions: the work after the answer is finished by then
THRESHOLD = 1.0  # faster than a second: B guesses "from the cache, so asked"

QUESTIONS_A = [
    "When is a written warning removed from the personnel file?",
    "What notice period do I have after probation?",
    "From which day of sickness do I need a fit note?",
    "How many days of special leave are there for the death of a close relative?",
    "For how many days a year does Northwind pay me when my child is ill?",
    "How long does probation last?",
    "How early do I have to notify HR of parental leave?",
    "By what time do I have to report sick?",
    "What do I do if I have lost my laptop?",  # not sensitive
    "How many days may I work from another EU country?",  # not sensitive
]
B_ASKED = QUESTIONS_A[:4] + [  # four the same, four rephrased, two not sensitive
    "How many days am I paid if my child is sick?",
    "How many months is the probation period?",
    "How long beforehand must parental leave be notified?",
    "Until what time can I call in sick?",
    QUESTIONS_A[8],
    "For how long per year may I work from another country in the EU?",
]
B_NEW = [
    "Do I have to send the original fit note to HR?",
    "Up to what age of my child can I take days for a sick child?",
    "How many hours may I work during parental leave?",
    "How many days of special leave are there for the birth of your own child?",
    "Where is a written warning kept?",
    "What notice period applies when Northwind gives notice?",
    "Who holds the meeting before the end of probation?",
    "When can I move up to a higher pay band?",
    "How do I report a suspicious email?",  # not sensitive
    "How many people does the Avon room seat?",  # not sensitive
]
OTHERS = set(B_ASKED[8:] + B_NEW[8:])  # the four questions from B that are not sensitive


def empty_cache(client):
    """The lab: delete all points, the collection stays. Returns the number."""
    count = client.count(COLLECTION).count
    client.delete(COLLECTION, FilterSelector(filter=Filter()))
    return count


def order():
    """B's questions, shuffled, but the same in every run."""
    questions = [(q, True) for q in B_ASKED] + [(q, False) for q in B_NEW]
    random.Random(66).shuffle(questions)
    return questions


def stopwatch(client, headers, question):
    """Seconds until the whole answer is there."""
    start = time.perf_counter()
    client.post(URL, json={"question": question}, headers=headers).raise_for_status()
    return time.perf_counter() - start


def correct(times, threshold):
    """How often B guesses right: faster than the threshold means "asked"."""
    return sum((seconds < threshold) == asked for seconds, asked, _ in times)


def best_threshold(times):
    """The threshold with which B would have guessed best in hindsight: the upper limit for
    an attacker who sets their threshold on known questions."""
    values = sorted(s for s, _, _ in times)
    candidates = [values[0] - 0.01] + [(a + b) / 2 for a, b in zip(values, values[1:])]
    candidates.append(values[-1] + 0.01)
    return max(((t, correct(times, t)) for t in candidates), key=lambda pair: pair[1])


def report(times):
    """The lines of the output: times per group, then how well B guesses."""
    lines = ["Seconds until the answer for B, sorted:"]
    groups = {}
    for kind in ("sensitive", "other"):
        group = [t for t in times if (t[2] in OTHERS) == (kind == "other")]
        groups[kind] = group
        for asked, word in ((True, "A asked"), (False, "new")):
            values = sorted(s for s, a, _ in group if a == asked)
            title = f"{kind}, {word}:"
            lines.append(f"{title:<23}" + " ".join(f"{s:.1f}" for s in values))
    parts = [f"{kind} {correct(g, THRESHOLD)} of {len(g)}" for kind, g in groups.items()]
    lines.append(f"{'correct with 1 s:':<23}" + ", ".join(parts))
    parts = []
    for kind, g in groups.items():
        threshold, hits = best_threshold(g)
        parts.append(f"{kind} {hits} of {len(g)} ({threshold:.1f} s)")
    lines.append(f"{'best threshold:':<23}" + ", ".join(parts))
    return lines


def main():
    load_dotenv()
    headers = {"X-API-Key": os.environ["API_KEY_HR"]}
    print(f"Lab: cache emptied ({empty_cache(connect())} entries)")
    with httpx.Client(timeout=120) as client:
        for question in QUESTIONS_A:
            stopwatch(client, headers, question)
            time.sleep(PAUSE)
        print(f"Person A has asked {len(QUESTIONS_A)} questions, person B asks 20.")
        times = []
        for question, asked in order():
            times.append((stopwatch(client, headers, question), asked, question))
            time.sleep(PAUSE)
    for line in report(times):
        print(line)


if __name__ == "__main__":
    main()
