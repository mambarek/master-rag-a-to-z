"""New in 6.7: debugging with a system. Checks one case layer by layer, from the measurement
to the check; the first error counts.

One case:      uv run python debugging.py "When are core hours?"   (or its number)
Own question:  uv run python debugging.py "Question" --source file.md#Section \
                 --keyword …
All errors:    uv run python debugging.py --all run.json   (from gate.py --run)
"""
import argparse
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from assistant import K, NOT_THERE, ROLES, Assistant, key
from document import load_chunks
from gate import NOT_IN_VIEW, check, contains, load_cases, shorten
from index import compare, embedding_text
from rerank import CANDIDATES

LAYERS = ("Measurement", "Data", "Chunks", "Search", "Prompt", "Model", "Check")
WINDOW = int(os.environ.get("WINDOW", "4096"))  # the context window from 1.2
CHARS_PER_TOKEN = 4.2  # measured on the handbook: 4.30 characters per token, a bit cautious
CUT = 0.75  # if the server reads less than three quarters of the estimate, it has cut
SIGNS = {True: "✓", False: "✗", None: "·"}


@dataclass
class Diagnosis:
    layer: str
    ok: bool | None  # None: only a hint, never counts as an error
    text: str
    kind: str = ""   # the kind of error, for counting


def quoted(words):
    return ", ".join(f"“{w}”" for w in words)


def other_form(keyword, text):
    """A word in the text with the same beginning (at least five characters), but different."""
    for word in re.findall(r"\w+", keyword):
        if len(word) < 5:
            continue
        for t in re.findall(r"\w+", text):
            if t.casefold() != word.casefold() and t.casefold().startswith(
                    word[:5].casefold()):
                return t
    return None


def measurement(case, text, evidence):
    """Step 0: does the test measure the right thing? Three hints, a person has to decide.
    The answer counts, not the evidence. text None: no answer yet."""
    hints = []
    for k in case["keywords"]:
        if case.get("reference_answer") and not contains(case["reference_answer"], k):
            hints.append(Diagnosis("Measurement", None, f"“{k}” is missing from your own "
                                   "reference answer", "reference answer"))
        if text is None or contains(text, k):
            continue
        form = other_form(k, text)
        if form:
            hints.append(Diagnosis("Measurement", None, f"“{form}” instead of “{k}” in the "
                                   "answer", "word form"))
        if contains(" ".join(evidence), k):
            hints.append(Diagnosis("Measurement", None, f"“{k}” is in the evidence, not in "
                                   "the answer", "only in evidence"))
    return hints or [Diagnosis("Measurement", True, "nothing unusual")]


def is_in(parts, word):
    """In the section as a whole or in one chunk with its heading, as in the prompt."""
    return (contains(" ".join(c.text for c in parts), word)
            or any(contains(embedding_text(c), word) for c in parts))


def data(new, gone, source_chunks, allowed, keywords):
    """Data: is the index up to date, may the role read the source, is it in there?"""
    if new or gone:
        return [Diagnosis("Data", False, f"index out of date ({new} new, {gone} gone): "
                          "run index.py", "out of date")]
    if not source_chunks:
        return [Diagnosis("Data", False, "this section does not exist in the handbook",
                          "not in handbook")]
    readable = [c for c in source_chunks if c.access in allowed]
    blocked = sorted({c.access for c in source_chunks if c.access not in allowed})
    reason = ("in quarantine (check.py)" if "quarantine" in blocked
              else f"only for {', '.join(blocked)}")
    if blocked and not readable:
        return [Diagnosis("Data", False, f"source excluded, {reason}. Intended?",
                          "excluded")]
    only_blocked = [k for k in keywords  # the search only sees the readable chunks
                    if is_in(source_chunks, k) and not is_in(readable, k)]
    if only_blocked:
        return [Diagnosis("Data", False, f"{quoted(only_blocked)} only in the blocked "
                          f"chunk, {reason}. Intended?", "excluded")]
    missing = [k for k in keywords if not is_in(source_chunks, k)]
    if missing:
        return [Diagnosis("Data", False, f"not in the section: {quoted(missing)}",
                          "missing in section")]
    found = [Diagnosis("Data", True, "index up to date, source allowed, keywords are in the "
                       "section")]
    if blocked:  # one chunk blocked, the other one carries the answer
        found.append(Diagnosis("Data", None, f"one chunk of the source blocked, {reason}",
                               "partly excluded"))
    return found


def chunks(source_chunks, keywords):
    """Chunks: is every keyword in a single chunk?"""
    whole = " ".join(c.text for c in source_chunks)  # the section as a whole
    split = [k for k in keywords if contains(whole, k)  # per chunk with heading:
             and not any(contains(embedding_text(c), k) for c in source_chunks)]
    if split:
        return Diagnosis("Chunks", False, f"split across two chunks: {quoted(split)}",
                         "split")
    count = "1 chunk" if len(source_chunks) == 1 else f"{len(source_chunks)} chunks"
    return Diagnosis("Chunks", True, f"every keyword in one chunk ({count} in the section)")


def columns(p):
    """The ranks of a chunk before the reranker."""
    words = f"keywords {p['keywords'][0]}" if p["keywords"][0] else "no shared word"
    return f"dense {p['dense'][0]}, {words}, mix {p['mix'][0]}"


def search(places, k, candidates):
    """Search: the best place of all chunks of the source, and where else it got lost."""
    if not places:
        return Diagnosis("Search", None, "no chunk the role may read")
    at_reranker = [p for p in places if p["reranker"][0] is not None]
    if not at_reranker:
        p = min(places, key=lambda p: p["mix"][0])
        return Diagnosis("Search", False, f"not among the {candidates} candidates: "
                         f"{columns(p)}", "not a candidate")
    p = min(at_reranker, key=lambda p: p["reranker"][0])
    after, before = p["reranker"][0], p["mix"][0]
    if after <= k:
        return Diagnosis("Search", True, f"place {after} of {k} ({columns(p)})")
    if after > before:
        return Diagnosis("Search", False, f"the reranker pushes it from place {before} to "
                         f"{after}, {k} go into the prompt", "pushed back by reranker")
    if after == before:
        return Diagnosis("Search", False, f"stays at place {after} with the reranker, {k} "
                         "go into the prompt", "cut off by K")
    return Diagnosis("Search", False, f"the reranker lifts it from place {before} to "
                     f"{after}, {k} go into the prompt", "cut off by K")


def best_rank(places):
    ranks = [p["reranker"][0] for p in places if p["reranker"][0] is not None]
    return min(ranks) if ranks else float("inf")  # inf: not among the candidates


def deciding_places(keywords, pairs):
    """Every keyword needs a chunk with it in the prompt. What counts are the places of the
    chunks of the keyword that was found worst; important with several sources."""
    groups = [[p for c, p in pairs if contains(embedding_text(c), k)] for k in keywords]
    groups = [g for g in groups if g] or [[p for _, p in pairs]]
    return max(groups, key=best_rank)


def ahead(places, candidates, sources=()):
    """Hint: which other chunks the reranker has put in front of the source."""
    ranks = [p["reranker"][0] for p in places if p["reranker"][0] is not None]
    if not ranks or min(ranks) == 1 or not candidates:
        return []
    names = [c["chunk"] for c in candidates[:min(ranks) - 1] if c["chunk"] not in sources]
    return [Diagnosis("Search", None, "ahead: " + ", ".join(names))] if names else []


def prompt(place_in_prompt, prompt_tokens, window, chars=None):
    """Prompt: is the source in the prompt, does the prompt fit into the context window?
    Ollama cuts silently and only reports what it has read; hence the comparison with the
    characters."""
    estimated = round(chars / CHARS_PER_TOKEN) if chars else None
    if prompt_tokens is not None and estimated and prompt_tokens < CUT * estimated:
        return Diagnosis("Prompt", False, f"only {prompt_tokens} of about {estimated} tokens "
                         "read: the server has cut", "too long")
    if prompt_tokens is not None and prompt_tokens >= window:
        return Diagnosis("Prompt", False, f"{prompt_tokens} tokens with a context window of "
                         f"{window}: it gets cut", "too long")
    if place_in_prompt is None:
        return Diagnosis("Prompt", False, "the source is not in the prompt",
                         "missing in prompt")
    tokens = ("tokens unknown (prompt cache)" if prompt_tokens is None
              else f"{prompt_tokens} of {window} tokens")
    return Diagnosis("Prompt", True, f"source as [{place_in_prompt}], {tokens}")


def model(keywords, text, evidence, in_handbook, supported, source_in_prompt):
    """Model: what has it made of the source?"""
    if not source_in_prompt:
        return Diagnosis("Model", None, "not rated: the source was not in the prompt")
    if not in_handbook:
        return Diagnosis("Model", False, "says “not in the handbook”, although the source is "
                         "in the prompt", "overlooked")
    if not evidence:
        return Diagnosis("Model", False, "answers without evidence", "without evidence")
    if not supported:
        return Diagnosis("Model", False, "a piece of evidence is not word for word in the "
                         "sources", "not word for word")
    missing = [k for k in keywords if not contains(text, k)]
    if not missing:
        return Diagnosis("Model", True, "all keywords are in the answer")
    in_evidence = [k for k in missing if contains(" ".join(evidence), k)]
    entirely = [k for k in missing if k not in in_evidence]
    if in_evidence:
        rest = f"; missing entirely: {quoted(entirely)}" if entirely else ""
        return Diagnosis("Model", False, f"read, left out when writing: "
                         f"{quoted(in_evidence)}{rest}", "left out")
    return Diagnosis("Model", False, f"neither in the evidence nor in the answer: "
                     f"{quoted(missing)}", "missing entirely")


def verdict(in_handbook, supported):
    """Check: what did supported from 5.1 decide?"""
    if not in_handbook:
        return Diagnosis("Check", True, "nothing to check: the model says “not there”")
    if not supported:
        return Diagnosis("Check", True, "rejects the answer: a piece of evidence is not there")
    return Diagnosis("Check", True, "lets it through: all evidence is there word for word")


def without_source(text, not_there):
    """Questions without a source: the handbook does not cover it, "not there" is right."""
    found = [Diagnosis("Data", True, "intentionally nothing in the handbook")]
    if text == not_there:
        return found + [Diagnosis("Model", True, "says “not in the handbook”"),
                        Diagnosis("Check", True, "nothing let through")]
    return found + [Diagnosis("Model", False, "answers although the handbook does not cover "
                              "it", "answers anyway"),
                    Diagnosis("Check", False, "lets the answer through", "lets through")]


def first_error(diagnoses):
    """The first error in the order of the layers; hints do not count."""
    return next((d for d in diagnoses if d.ok is False), None)


def count(cases):
    """Per case the first error, counted by layer and kind."""
    counter = Counter()
    for diagnoses in cases:
        error = first_error(diagnoses)
        counter[(error.layer, error.kind) if error else ("passed", "")] += 1
    return counter


def line(diagnosis):
    return shorten(f"{SIGNS[diagnosis.ok]} {diagnosis.layer:12} {diagnosis.text}")


def heading(number, question):
    """The first line: the question, cut like the diagnoses, some only as a number."""
    return shorten(f"Question {number}" if number in NOT_IN_VIEW else f"Question: {question}")


def from_run(case, entry, source_chunks, allowed=("everyone",)):
    """All layers from a saved run (gate.py --run), without a model."""
    text, evidence = entry["text"], entry["evidence"]
    found = measurement(case, text, evidence)
    if not case["sources"]:
        return found + without_source(text, NOT_THERE)
    keywords = case["keywords"]
    found += data(0, 0, source_chunks, allowed, keywords)
    found.append(chunks(source_chunks, keywords))
    pairs = []  # every chunk the search knows, with its places from the run
    for source, per_chunk in entry["source_places"].items():
        readable = [c for c in source_chunks if key(c) == source and c.access in allowed]
        pairs += zip(readable, per_chunk)  # the same order as in the search
    places = deciding_places(keywords, pairs)
    found.append(search(places, K, CANDIDATES))
    found += ahead(places, entry.get("candidates", []), case["sources"])
    ranks = [p["reranker"][0] for p in places if p["reranker"][0] is not None]
    in_prompt = min(ranks) if ranks and min(ranks) <= K else None
    tokens = (entry["usage"] or {}).get("prompt_tokens")
    found.append(prompt(in_prompt, tokens, WINDOW, entry.get("prompt_chars")))
    found.append(model(keywords, text, evidence, entry["in_handbook"], entry["supported"],
                       in_prompt is not None))
    found.append(verdict(entry["in_handbook"], entry["supported"]))
    return found


def check_case(assistant, case, client):
    """One case live: first the data, without the search; then search and model as in the
    gate."""
    every = load_chunks()
    source_chunks = [c for c in every if key(c) in case["sources"]]
    new, gone = compare(client, every)
    if new or gone:  # otherwise the search stops with a KeyError
        return measurement(case, None, []) + data(len(new), len(gone), source_chunks, [], [])
    entry = check(assistant, case, True, full=True)
    return from_run(case, entry, source_chunks, assistant.search.allowed)


def find_case(given, cases):
    """A test case by its number (line in the test set) or the wording of the question."""
    if given.isdigit() and 1 <= int(given) <= len(cases):
        return int(given), cases[int(given) - 1]
    for n, case in enumerate(cases, 1):
        if case["question"] == given:
            return n, case
    return None


def show_all(run, cases):
    """All cases of a run: per case the first error, counted by layer and kind."""
    if not all("evidence" in e for e in run.values()):
        raise SystemExit("That is not a run with evidence. Save one first: "
                         "uv run python gate.py --run run.json")
    every = load_chunks()
    results, numbers, hints = [], {}, 0
    for n, case in enumerate(cases, 1):
        if case["question"] not in run:
            continue
        source_chunks = [c for c in every if key(c) in case["sources"]]
        diagnoses = from_run(case, run[case["question"]], source_chunks)
        results.append(diagnoses)
        error = first_error(diagnoses)
        numbers.setdefault((error.layer, error.kind) if error else ("passed", ""),
                           []).append(n)
        hints += any(d.layer == "Measurement" and d.ok is None for d in diagnoses)
    order = {layer: i for i, layer in enumerate(LAYERS)}
    counter = count(results)
    print(f"{'Layer':12}{'Kind':28}{'Cases':>5}  Numbers in the test set")
    for (layer, kind), n in sorted(counter.items(), key=lambda e: (
            order.get(e[0][0], len(LAYERS)), -e[1])):
        print(shorten(f"{layer:12}{kind:28}{n:>5}  "
                      f"{', '.join(map(str, numbers[layer, kind]))}"))
    cases_with = "1 case" if hints == 1 else f"{hints} cases"
    print(f"Hints on the measurement in {cases_with}, one by one: debugging.py <number>")


def main():
    parser = argparse.ArgumentParser(description="Debugging layer by layer")
    parser.add_argument("question", nargs="?", help="question from the test set or its number")
    parser.add_argument("--source", action="append", default=[], help="file.md#Section")
    parser.add_argument("--keyword", action="append", default=[])
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--all", metavar="RUN", help="run from gate.py --run")
    args = parser.parse_args()
    cases = load_cases()
    if args.all:
        show_all(json.loads(Path(args.all).read_text(encoding="utf-8")), cases)
        return
    if not args.question:
        parser.error("give a question or --all")
    number, case = find_case(args.question, cases) or (None, None)
    if args.source:
        number, case = None, {"question": args.question, "sources": args.source,
                              "keywords": args.keyword}
    if case is None:
        parser.error("the question is not in the test set: give --source file.md#Section "
                     "and --keyword")
    assistant = Assistant(args.role)
    print(heading(number, case["question"]))
    diagnoses = check_case(assistant, case, assistant.search.client)
    for diagnosis in diagnoses:
        print(line(diagnosis))
    error = first_error(diagnoses)
    print(f"→ first error: {error.layer} ({error.kind})" if error
          else "→ no error found")


if __name__ == "__main__":
    main()
