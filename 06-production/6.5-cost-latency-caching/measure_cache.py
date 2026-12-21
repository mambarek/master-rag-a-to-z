"""New in 6.5: measurements of the caches, one per command. Measurements with the answer cache
write to a collection of their own and start empty; they never touch the API's cache.

uv run python measure_cache.py same        PromptCache: the test set twice, rephrasings
uv run python measure_cache.py similar     similarity of the question pairs as text bars
uv run python measure_cache.py thresholds  hits and false hits per threshold
uv run python measure_cache.py examples    the lookalikes with the highest similarity
uv run python measure_cache.py check       check step from the grey zone on, pair by pair
uv run python measure_cache.py full        all answers in the cache, then search each question
uv run python measure_cache.py test-set    the test set with a cache that fills up
uv run python measure_cache.py roles       everyone and hr never hit each other's entries
uv run python measure_cache.py clean-up    delete old states and what has expired
uv run python measure_cache.py forget "Question"
uv run python measure_cache.py clear
"""
import argparse
import copy
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from gate import contains

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
QUESTION_PAIRS = HERE / "question_pairs.jsonl"
REFERENCE = HERE / "reference.json"
NOT_THERE = "That is not in the handbook."  # as in assistant.py, without loading the models
WIDTH = 86  # characters per line in the terminal
BOUNDS = [round(0.50 + 0.05 * i, 2) for i in range(11)]  # bins for the text bars
THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MEASURE_COLLECTION = "answer_cache_measurement"  # only for measurements, the API never reads it


def load_jsonl(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_reference():
    if not REFERENCE.exists():
        raise SystemExit("Create a reference first: uv run python gate.py --reference")
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def count(rephrased, lookalike, threshold):
    """How many rephrasings and how many lookalikes are at or above the threshold?"""
    return sum(s >= threshold for s in rephrased), sum(s >= threshold for s in lookalike)


def distribution(values, bounds):
    """Number of values per bin. Below counts into the first bin, above into the last."""
    counts = [0] * (len(bounds) - 1)
    for v in values:
        b = sum(v >= x for x in bounds[1:-1])
        counts[b] += 1
    return counts


def bar(counts, most, width=3):
    """One character per bin, taller for more values. Blank means: no value."""
    chars = "▁▂▃▄▅▆▇█"
    parts = [chars[max(0, round(n / most * 8) - 1)] if n else " " for n in counts]
    return "".join(p * width for p in parts)


def passed(case, text):
    """As in the gate: all keywords as whole words, without a source the refusal."""
    if case["sources"]:
        return all(contains(text, k) for k in case["keywords"])
    return text == NOT_THERE


def shorten(text, width=WIDTH):
    """One line for the terminal, cut at a word boundary if possible."""
    if len(text) <= width:
        return text
    part = text[:width - 2]
    if " " not in part:
        return text[:width - 1] + "…"
    return part[:part.rfind(" ")] + " …"


def pairs_with_answer(pairs, reference):
    """Only pairs whose question has an answer: the cache does not store refusals."""
    return [p for p in pairs if reference[p["question"]]["text"] != NOT_THERE]


def progress(n, total):
    print(f"\r{n} of {total}", end="", flush=True)
    if n == total:
        print("\r" + " " * 20 + "\r", end="")  # clear the line again


def similar_questions(nearest):
    """The similar questions of the test set: how close does the nearest stored question get?"""
    above = sum(s >= 0.75 for s in nearest)
    return (f"{len(nearest)} similar questions of the test set: at most "
            f"{max(nearest):.3f}; {above} of them from 0.75")


def example_lines(similarity, stored, new):
    return [shorten(f"{similarity:.3f}  {stored}"), shorten(f"{'':7}{new}")]


def hit_lines(n, question, data, text):
    """Part 6: a hit in three lines: new question, where it comes from, answer."""
    from assistant import cache_line

    return [shorten(f"{n}: {question}"), shorten(f"    {cache_line(data)[10:]}"),
            shorten(f"    → {text}")]


def sec(seconds):
    return f"{seconds:.2f} s"


def similarities(model, pairs):
    """Cosine per pair: stored question against rephrasing and against lookalike."""
    def vectors(kind):
        return model.encode([p[kind] for p in pairs], normalize_embeddings=True)

    question = vectors("question")
    rephrased = (question * vectors("rephrased")).sum(axis=1)
    lookalike = (question * vectors("lookalike")).sum(axis=1)
    return [float(s) for s in rephrased], [float(s) for s in lookalike]


def embedding():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-m3")  # as in the assistant


def assistant_with_cache():
    from assistant import Assistant
    from cache import AnswerCache

    assistant = Assistant()
    assistant.cache = AnswerCache(assistant)
    return assistant


def measurement_cache(assistant):
    """An empty answer cache just for one measurement, in its own collection."""
    from cache import AnswerCache

    cache = AnswerCache(assistant, collection=MEASURE_COLLECTION)
    cache.clear()
    return cache


def cache_data(trace):
    return next(s["data"] for s in trace.spans if s["name"] == "cache")


def measure_same(args):
    """Part 3: the PromptCache only hits for exactly the same prompt."""
    from assistant import Assistant, numbered
    from cache import PromptCache

    assistant = Assistant()
    assistant.prompt_cache = PromptCache()
    cases = load_jsonl(TEST_SET)
    for round_ in (1, 2):
        times, hits = [], 0
        for n, case in enumerate(cases, 1):
            start = time.perf_counter()
            sources = numbered(assistant.find(case["question"]))
            parameters = assistant.parameters(case["question"], sources)
            hits += assistant.prompt_cache.get(parameters) is not None
            assistant.decide(case["question"], sources)
            times.append(time.perf_counter() - start)
            progress(n, len(cases))
        print(f"Round {round_}: median {sec(statistics.median(times))} per question, "
              f"{hits} of {len(cases)} from the cache")
    pairs = load_jsonl(QUESTION_PAIRS)
    hits = 0
    for n, p in enumerate(pairs, 1):
        sources = numbered(assistant.find(p["rephrased"]))
        parameters = assistant.parameters(p["rephrased"], sources)
        hits += assistant.prompt_cache.get(parameters) is not None
        progress(n, len(pairs))
    print(f"Rephrasings: {hits} of {len(pairs)} from the cache")


def measure_similar(args):
    """Part 4: how similar are rephrasing and lookalike to the stored question?"""
    pairs = load_jsonl(QUESTION_PAIRS)
    rephrased, lookalike = similarities(embedding(), pairs)
    counts = distribution(rephrased, BOUNDS), distribution(lookalike, BOUNDS)
    most = max(counts[0] + counts[1])
    print(f"{len(pairs)} pairs, similarity to the stored question:")
    print(f"{'':16}0.50{' ' * 9}0.75{' ' * 9}1.00")
    print(f"{'Rephrasing':16}{bar(counts[0], most)}")
    print(f"{'Lookalike':16}{bar(counts[1], most)}")
    print(f"Median: rephrasing {statistics.median(rephrased):.2f}, "
          f"lookalike {statistics.median(lookalike):.2f}")
    closer = sum(a > r for r, a in zip(rephrased, lookalike))
    print(f"The lookalike is closer than the rephrasing: {closer} of {len(pairs)}")


def measure_thresholds(args):
    """Part 4: hits and false hits if the threshold alone decides."""
    pairs = load_jsonl(QUESTION_PAIRS)
    model = embedding()
    rephrased, lookalike = similarities(model, pairs)
    print(f"{'Threshold':>9}  {'Hits':>9}  {'False hits':>11}")
    for threshold in THRESHOLDS:
        r, a = count(rephrased, lookalike, threshold)
        hits, false_hits = f"{r}/{len(pairs)}", f"{a}/{len(pairs)}"
        print(f"{threshold:>9.2f}  {hits:>9}  {false_hits:>11}")
    questions = [c["question"] for c in load_jsonl(TEST_SET) if c["kind"] == "similar"]
    stored = model.encode([p["question"] for p in pairs], normalize_embeddings=True)
    new = model.encode(questions, normalize_embeddings=True)
    nearest = (new @ stored.T).max(axis=1)
    print(similar_questions([float(s) for s in nearest]))


def measure_examples(args):
    """Part 4: the three lookalikes that come closest to their stored question."""
    pairs = load_jsonl(QUESTION_PAIRS)
    _, lookalike = similarities(embedding(), pairs)
    print("Similarity, stored question, below it the lookalike:")
    for s, p in sorted(zip(lookalike, pairs), key=lambda x: -x[0])[:3]:
        print(*example_lines(s, p["question"], p["lookalike"]), sep="\n")


def measure_check(args):
    """Part 5: the check step from the grey zone on, each question against its own answer."""
    from assistant import Assistant
    from cache import GREY_ZONE

    reference = load_reference()
    everything = load_jsonl(QUESTION_PAIRS)
    pairs = pairs_with_answer(everything, reference)
    assistant = Assistant()
    cache = measurement_cache(assistant)
    rephrased, lookalike = similarities(assistant.search.model, pairs)
    cache.fits("Test?", "Test.", "Test?")  # warm up: the model is loaded
    hits, false_hits, times, checked = 0, [], [], [0, 0]
    for n, (p, r, a) in enumerate(zip(pairs, rephrased, lookalike), 1):
        answer = reference[p["question"]]["text"]
        for kind, s in (("rephrased", r), ("lookalike", a)):
            if s < GREY_ZONE:
                continue
            checked[kind == "lookalike"] += 1
            start = time.perf_counter()
            yes = cache.fits(p["question"], answer, p[kind])
            times.append(time.perf_counter() - start)
            hits += yes and kind == "rephrased"
            if yes and kind == "lookalike":
                false_hits.append((s, p))
        progress(n, len(pairs))
    without = count(rephrased, lookalike, GREY_ZONE)[1]
    print(f"{len(pairs)} pairs with a stored answer "
          f"(the cache does not store {len(everything) - len(pairs)} refusals)")
    print(f"Grey zone from {GREY_ZONE:.2f}: {checked[0]} rephrasings and "
          f"{checked[1]} lookalikes checked, median {sec(statistics.median(times))}")
    print(f"Hits:       {hits} of {len(pairs)} rephrasings")
    print(f"False hits: {len(false_hits)} of {len(pairs)} lookalikes, without check {without}")
    for s, p in false_hits[:3]:
        print(shorten(f"  {s:.3f} “{p['lookalike']}”"))


def measure_full(args):
    """Part 5: all answers in the cache. Now the nearest neighbour in the whole cache counts."""
    from assistant import Assistant

    reference = load_reference()
    pairs = load_jsonl(QUESTION_PAIRS)
    assistant = Assistant()
    cache = measurement_cache(assistant)
    stored = 0
    for p in pairs_with_answer(pairs, reference):
        r = reference[p["question"]]
        stored += cache.save(p["question"], r["text"], [], r["found"])
    hits, foreign, false_hits, times = 0, 0, [], {"with": [], "without": []}
    for n, p in enumerate(pairs, 1):
        for kind in ("rephrased", "lookalike"):
            start = time.perf_counter()
            lookup = cache.search(p[kind])
            duration = time.perf_counter() - start
            checked = lookup.kind in ("checked", "rejected")
            times["with" if checked else "without"].append(duration)
            if lookup.hit and kind == "rephrased":
                hits += 1
                foreign += lookup.entry["question"] != p["question"]
            if lookup.hit and kind == "lookalike":
                false_hits.append((lookup.similarity, p[kind]))
        progress(n, len(pairs))
    print(f"Cache with {stored} answers from the reference")
    print(f"Rephrasings: {hits} of {len(pairs)} hits, "
          f"{foreign} of them on a different question")
    print(f"Lookalikes: {len(false_hits)} of {len(pairs)} false hits")
    for s, question in false_hits[:4]:
        print(shorten(f"  {s:.3f} “{question}”"))
    median = {k: sec(statistics.median(v)) if v else "–" for k, v in times.items()}
    print(f"Lookup: median {median['with']} with check, {median['without']} without")


def measure_test_set(args):
    """Part 6: the test set with a cache that fills up along the way."""
    from assistant import Assistant
    from gate import worse
    from tracing import Trace

    reference = load_reference()
    cases = load_jsonl(TEST_SET)
    assistant = Assistant()
    assistant.cache = measurement_cache(assistant)
    now, hits = {}, []
    for n, case in enumerate(cases, 1):
        trace = Trace()
        text, _, _ = assistant.respond(case["question"], trace)
        data = cache_data(trace)
        if data["kind"] in ("same", "checked"):
            hits.append((n, case["question"], data, text))
        now[case["question"]] = {"answer": passed(case, text), "text": text}
        progress(n, len(cases))
    before = sum(reference[q]["answer"] for q in now)
    lost = worse(reference, now)
    passing = sum(r["answer"] for r in now.values())
    print(f"{len(cases)} questions with a growing cache: {len(hits)} hits, "
          f"{passing} passed (reference {before}), {len(lost)} worse")
    for hit in hits[:2]:  # two examples, the output stays at 8 lines
        print(*hit_lines(*hit), sep="\n")
    similar = [c for c in cases if c["kind"] == "similar"]
    lookups = [(c, assistant.cache.search(c["question"])) for c in similar]
    found = [(c, lookup) for c, lookup in lookups if lookup.hit]
    wrong = sum(not passed(c, lookup.entry["answer"]) for c, lookup in found)
    print(f"Similar questions once more: {len(found)} of {len(similar)} "
          f"from the cache, {wrong} of them wrong")


def measure_roles(args):
    """Part 7: every role has its own state. Their entries never meet."""
    from assistant import ROLES, Assistant, cache_line
    from hybrid import Search
    from tracing import Trace

    everyone = Assistant()
    hr = copy.copy(everyone)  # its own search, the same models, as in api.py
    hr.search = Search(everyone.search.client, everyone.search.model, ROLES["hr"])
    everyone.cache, hr.cache = measurement_cache(everyone), measurement_cache(hr)
    probation = "How long is the probation period?"
    leave = "How many days of annual leave do I get?"
    for role, assistant, question in (("hr", hr, probation),
                                      ("everyone", everyone, probation),
                                      ("everyone", everyone, leave),
                                      ("hr", hr, leave)):
        trace = Trace()
        text, _, _ = assistant.respond(question, trace)
        print(shorten(f"{role}: {question}"))
        print(shorten(f"  {cache_line(cache_data(trace))[10:]} → {text}"))


def clean_up(args):
    """Part 6: deletes entries whose state no role has any more, and what has expired."""
    from assistant import ROLES, Assistant
    from cache import AnswerCache, old_entries, state_of
    from hybrid import Search

    base = Assistant()
    states = set()
    for allowed in ROLES.values():  # the state only needs the search of the role
        search = Search(base.search.client, base.search.model, allowed)
        states.add(state_of(SimpleNamespace(search=search)))
    gone = AnswerCache(base).clean_up(states)
    print(f"Answer cache: {old_entries(gone)} deleted")


def forget(args):
    """Deletes the entry for one question, role everyone (wrong answer, right to erasure)."""
    assistant = assistant_with_cache()
    question = " ".join(args.question)
    there = assistant.cache.forget(question)
    print(shorten(f"{'Forgotten' if there else 'Not in the cache'}: “{question}”"))


def clear(args):
    assistant = assistant_with_cache()
    assistant.cache.clear()
    print(f"Collection {assistant.cache.collection} is empty")


COMMANDS = {"same": measure_same, "similar": measure_similar,
            "thresholds": measure_thresholds, "examples": measure_examples,
            "check": measure_check, "full": measure_full, "test-set": measure_test_set,
            "roles": measure_roles, "clean-up": clean_up, "forget": forget, "clear": clear}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("question", nargs="*", help="only for forget")
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
