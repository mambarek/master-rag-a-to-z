"""New in 8.3: measuring all routes. Measurement A: search only, the cases from 7.5.
Measurement B: gathering questions and questions without an answer, end to end. Every run
builds everything anew.

  uv run python measure.py run 1             # the long step: extraction, reports, answers
  uv run python measure.py corpus            # for LightRAG: corpus and questions as JSON
  uv run lightrag_trial.py insert            # then contexts and own (its own environment)
  uv run python measure.py lightrag          # contexts from LightRAG with our prompt
  uv run python measure.py summarize         # after three runs and LightRAG
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

import knowledge_graph as kg

FOLDER = Path(__file__).parent
MEASUREMENTS = FOLDER / "measurements"
LIGHTRAG = MEASUREMENTS / "lightrag"
QUESTIONS = FOLDER / "gathering_questions.jsonl"
TEST_SET = FOLDER.parents[1] / "07-agents/7.5-router/test_set.jsonl"
ROUTES_A = ("vector3", "vector5", "vector10", "vector_same", "local", "vector5_local")
# Only a suggestion for the check by hand: does the answer say that nothing is in the text?
NOT_IN_TEXT = re.compile(
    r"\b(says?|said|states?|mentions?|contains?|specif(y|ies))\b[^.\n]{,20}"
    r"\b(nothing|no)\b|\bno (information|details|mention|reference)\b"
    r"|\bnothing about\b|\bnot (in|part of) the (text|handbook|reports?)\b"
    r"|\bnot provid\w*[^.\n]{,20}\b(information|details)\b"
    # or the negation first, then the verb; a full stop after a number ("1.") is no end
    r"|(\bnot\b|n't\b|\bnothing\b|\bno\b)(?:[^.\n]|(?<=\d)\.){,80}?"
    r"\b(mention\w*|stated?|specif\w*|contain\w*|say|says|said|find|found)\b",
    re.IGNORECASE)


def pattern(keyword):
    """\\b at the front: "50" does not hit "150"; before a number also no full stop or
    comma, otherwise "500" would hit "1,500". \\b at the end only for short keywords and
    numbers at the end: "EU" not in "Europe", "F-24" not in "F-245", but "park" in
    "parking"."""
    if keyword[0].isdigit():
        front = r"(?<![\d.,])\b"
    else:  # "£60": there is no word boundary in front of £
        front = r"\b" if keyword[0].isalnum() else ""
    short = len(keyword) <= 3 or keyword[-1].isdigit()
    back = r"\b" if short and keyword[-1].isalnum() else ""
    return re.compile(rf"{front}{re.escape(keyword)}{back}", re.IGNORECASE)


def grade(answer, parts):
    """One group of keywords per part; the part counts if one of them occurs."""
    return [any(pattern(k).search(answer) for k in group) for group in parts]


def says_not_there(answer):
    return bool(NOT_IN_TEXT.search(answer))


def test_set():
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    return [{"id": f"t{i:03d}", **json.loads(line)} for i, line in enumerate(lines)]


def cases_a(texts):
    """Measurement A: cases from 7.5 with sources, all of which are in the corpus."""
    return [c for c in test_set() if c["sources"] and set(c["sources"]) <= set(texts)]


def questions_b():
    """Measurement B: the 14 gathering questions, then the five cases "missing" from 7.5."""
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    missing = [{"id": c["id"], "subkind": "missing", "question": c["question"],
                "sources": [], "parts": []} for c in test_set() if c["kind"] == "missing"]
    return [json.loads(line) for line in lines] + missing


def found(case, delivered):
    """For chains and multiple sources all of them must be there, otherwise one."""
    needed = all if case["kind"] in ("chain", "multiple") else any
    return needed(s in delivered for s in case["sources"])


def search_a(routes, question):
    """The sections each route delivers, without an answer (takes only seconds)."""
    delivered = {"vector3": routes.vector.search(question, 3)}
    for route in ROUTES_A[1:]:
        delivered[route] = routes.sections(route, question)[0]
    return delivered


def bootstrap(a, b, n=10_000, seed=0):
    """Paired over the questions: draw questions with replacement, sum of the differences
    b - a. Returns the difference and the range in which 95 of 100 draws lie."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    low, high = np.percentile(diff[draws].sum(axis=1), [2.5, 97.5])
    return float(diff.sum()), float(low), float(high)


def majority(lists):
    """Per part: found if found in more than half of the runs (2 of 3)."""
    return [sum(values) * 2 > len(values) for values in zip(*lists)]


def md5(data):
    return hashlib.md5(data).hexdigest()


def corpus_md5(texts):
    return md5(json.dumps(texts, ensure_ascii=False).encode())


def inputs_md5(texts):
    """What LightRAG and all runs must have in common: questions, test set, corpus."""
    return {"questions": md5(QUESTIONS.read_bytes()),
            "test_set": md5(TEST_SET.read_bytes()), "corpus": corpus_md5(texts)}


def ollama_ps():
    try:
        return subprocess.run(["ollama", "ps"], capture_output=True, text=True,
                              timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"not available: {error}"


def write_line(file, line):
    file.write(json.dumps(line, ensure_ascii=False) + "\n")
    file.flush()


def index_costs(costs, purpose, seconds):
    tokens = costs.tokens[f"{purpose} in"] + costs.tokens[f"{purpose} out"]
    return {"seconds": round(seconds, 1), "calls": costs.calls[purpose], "tokens": tokens}


def tokens(costs, direction):
    """Sum over all purposes, only input ("in") or only output ("out")."""
    return sum(v for k, v in costs.tokens.items() if k.endswith(f" {direction}"))


def line_b(q, route, r, costs, seconds):
    """One line of measurement B. Input and output separately: only then can you see later
    whether a prompt nearly filled the 4,096 tokens."""
    return {"id": q["id"], "subkind": q["subkind"], "route": route,
            "answer": r["answer"], "sections": r["sections"], "edges": r["edges"],
            "global_parts": r["parts"], "calls": sum(costs.calls.values()),
            "tokens": sum(costs.tokens.values()), "tokens_in": tokens(costs, "in"),
            "tokens_out": tokens(costs, "out"), "seconds": round(seconds, 2),
            "failures": dict(costs.failures)}


def write_header(target, header):
    (target / "header.json").write_text(json.dumps(header, ensure_ascii=False, indent=1),
                                        encoding="utf-8")


def run(number, folder=MEASUREMENTS):
    """One run: extraction, graph, communities, reports anew; then measurements A and B."""
    target = folder / f"run-{number}"
    if target.exists():
        raise SystemExit(f"{target} already exists. To repeat it, delete the folder first.")
    texts = kg.corpus()
    client = kg.connect()  # also loads the .env, only then read the environment
    warm = kg.answer(client, "The sky is blue.", "What color is it?", kg.Costs())
    if not warm:  # better now than after 41 empty extractions
        raise SystemExit("The model does not answer. Is the server running, "
                         "is LLM_MODEL right?")
    model = kg.load_model()
    target.mkdir(parents=True)
    code = FOLDER / "knowledge_graph.py"
    header = {"md5": {**inputs_md5(texts), "knowledge_graph.py": md5(code.read_bytes()),
                      "measure.py": md5(Path(__file__).read_bytes())},
              "model": os.environ["LLM_MODEL"],
              "extra_body": os.environ.get("LLM_EXTRA_BODY"),
              "start": time.strftime("%Y-%m-%d %H:%M"), "ollama_ps_before": ollama_ps()}
    write_header(target, header)

    costs = kg.Costs()
    start = time.time()
    extraction = kg.extract(client, texts, costs, target / "knowledge_graph.jsonl")
    header["index"] = {"extraction": index_costs(costs, "extraction", time.time() - start)}
    knowledge_graph, dropped = kg.build_knowledge_graph(extraction, model)
    groups = kg.communities(knowledge_graph)
    start = time.time()
    reports = kg.write_reports(client, knowledge_graph, groups, costs)
    header["index"]["reports"] = index_costs(costs, "report", time.time() - start)
    start = time.time()  # for comparison: the index of the vector search, only embeddings
    kg.VectorSearch(model, texts)
    header["index"]["embeddings"] = {"seconds": round(time.time() - start, 1)}
    kg.save_reports(target / "reports.json", groups, reports)
    inside = {k for c in groups for n in c for k in knowledge_graph.nodes[n]["sections"]}
    header["knowledge_graph"] = {"nodes": knowledge_graph.number_of_nodes(),
                                 "edges": knowledge_graph.number_of_edges(),
                                 "dropped": dict(dropped), "communities": len(groups),
                                 "reports_failed": sum(r is None for r in reports),
                                 "without_community": sorted(set(texts) - inside),
                                 "failures": dict(costs.failures)}
    routes = kg.Routes(texts, model, knowledge_graph, reports)

    with open(target / "search.jsonl", "w", encoding="utf-8") as out:  # measurement A
        for case in cases_a(texts):
            delivered = search_a(routes, case["question"])
            write_line(out, {"id": case["id"], "kind": case["kind"],
                             "delivered": {r: len(k) for r, k in delivered.items()},
                             "found": {r: found(case, k) for r, k in delivered.items()}})

    with open(target / "answers.jsonl", "w", encoding="utf-8") as out:  # measurement B
        for q in questions_b():
            for route in kg.ROUTES:  # fixed order
                costs = kg.Costs()
                start = time.time()
                r = routes.respond(client, route, q["question"], costs, q["sources"])
                line = line_b(q, route, r, costs, time.time() - start)
                write_line(out, line)
                n = f"{sum(grade(r['answer'], q['parts']))}/{len(q['parts'])}"
                print(f"{q['id']} {route:14} {n}  {line['seconds']:5.1f} s", flush=True)
    header["end"] = time.strftime("%Y-%m-%d %H:%M")
    header["ollama_ps_after"] = ollama_ps()
    write_header(target, header)


def write_corpus(target=MEASUREMENTS / "corpus.json"):
    """For lightrag_trial.py: the own environment of LightRAG does not have document.py."""
    texts = kg.corpus()
    data = {"md5": inputs_md5(texts),
            "texts": texts,
            "questions": [{"id": q["id"], "subkind": q["subkind"],
                           "question": q["question"]} for q in questions_b()]}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def lightrag_failures(line):
    """What lightrag_trial.py noted as an error or as a missing context."""
    failures = {}
    if line.get("error"):
        failures[f"lightrag {line['error']}"] = 1
    if line.get("no_context"):
        failures["lightrag without context"] = 1
    return failures


def lightrag_answer(client, folder=LIGHTRAG, questions=None):
    """Answer the contexts from LightRAG with our answer prompt, as for our own routes; plus
    the answers LightRAG gave itself (its own prompt, 32k).
    tokens stays empty: nobody counts the calls of LightRAG itself (keywords);
    tokens_in and tokens_out are only our answer call."""
    questions = {q["id"]: q for q in (questions or questions_b())}
    own = folder / "own.jsonl"
    with open(folder / "answers.jsonl", "w", encoding="utf-8") as out:
        for c in read_jsonl(folder / "contexts.jsonl"):
            q = questions[c["id"]]
            costs = kg.Costs()
            start = time.time()
            text = kg.answer(client, c["context"], q["question"], costs)
            failures = {**costs.failures, **lightrag_failures(c)}
            write_line(out, {"id": c["id"], "subkind": q["subkind"],
                             "route": f"lightrag_{c['mode']}", "answer": text,
                             "sections": None, "context_tokens": c["context_tokens"],
                             "calls": c["calls"] + sum(costs.calls.values()),
                             "tokens": None, "tokens_in": tokens(costs, "in"),
                             "tokens_out": tokens(costs, "out"),
                             "seconds": round(c["seconds"] + time.time() - start, 2),
                             "failures": failures})
        for o in read_jsonl(own) if own.exists() else []:
            write_line(out, {"id": o["id"], "subkind": questions[o["id"]]["subkind"],
                             "route": f"lightrag_own_{o['mode']}",
                             "answer": o["answer"], "sections": None,
                             "calls": o["calls"], "tokens": None,
                             "seconds": o["seconds"],
                             "failures": lightrag_failures(o)})


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_runs(folder):
    """All finished runs; stops if questions, corpus or code differ."""
    runs = []
    for path in sorted(folder.glob("run-*")):
        header = json.loads((path / "header.json").read_text(encoding="utf-8"))
        if "end" not in header:
            raise SystemExit(f"{path.name} is not finished")
        runs.append({"name": path.name, "header": header,
                     "answers": read_jsonl(path / "answers.jsonl"),
                     "search": read_jsonl(path / "search.jsonl")})
    if not runs:
        raise SystemExit(f"no runs in {folder}")
    for key in runs[0]["header"]["md5"]:
        if len({run_["header"]["md5"][key] for run_ in runs}) > 1:
            raise SystemExit(f"Runs not comparable: md5 of {key} differs")
    for key in ("model", "extra_body"):
        if len({run_["header"][key] for run_ in runs}) > 1:
            raise SystemExit(f"Runs not comparable: {key} differs")
    return runs


def check_complete(names, sources, questions):
    """Every route of every source must have all questions; otherwise a missing answer
    would silently count as zero parts found."""
    every = {q["id"] for q in questions}
    for name, answers in zip(names, sources):
        for route in dict.fromkeys(line["route"] for line in answers):
            missing = every - {line["id"] for line in answers if line["route"] == route}
            if missing:
                raise SystemExit(f"{name} incomplete: {route} without "
                                 f"{', '.join(sorted(missing))}")


def load_lightrag(folder, runs):
    """The answers of LightRAG (one run), if there are any; same questions, same corpus."""
    path = folder / "lightrag"
    if not (path / "answers.jsonl").exists():
        return []
    header = json.loads((path / "header.json").read_text(encoding="utf-8"))
    for key, value in header["md5"].items():
        if value != runs[0]["header"]["md5"][key]:
            raise SystemExit(f"LightRAG not comparable: md5 of {key} differs")
    return read_jsonl(path / "answers.jsonl")


def mean(values):
    return sum(values) / len(values) if values else 0.0


def table(head, rows):
    rule = "|" + "|".join("---" for _ in head) + "|"
    return ["| " + " | ".join(head) + " |", rule] + [
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def interval(result):
    d, low, high = result
    return f"{d:+.0f} [{low:+.0f}, {high:+.0f}]"


def summarize(folder=MEASUREMENTS, questions=None):
    """Majority 2 of 3 per part, mean, bootstrap against vector 5 and 10, costs, failures,
    questions without an answer, measurement A; writes summary.md."""
    runs = load_runs(folder)
    lightrag = load_lightrag(folder, runs)
    questions = questions or questions_b()
    gathering = [q for q in questions if q["subkind"] != "missing"]
    missing = [q for q in questions if q["subkind"] == "missing"]
    sources = [run_["answers"] for run_ in runs] + ([lightrag] if lightrag else [])
    check_complete([run_["name"] for run_ in runs] + ["lightrag"], sources, questions)
    per_run = [{(line["id"], line["route"]): line for line in a} for a in sources]
    routes = list(dict.fromkeys(line["route"] for a in sources for line in a))
    total = sum(len(q["parts"]) for q in gathering)

    def answers(qid, route):
        return [p[(qid, route)] for p in per_run if (qid, route) in p]

    per_question = {route: [sum(majority([grade(line["answer"], q["parts"])
                                          for line in answers(q["id"], route)]))
                            for q in gathering] for route in routes}
    rows_b = []
    for route in routes:
        with_route = [p for p in per_run if any(r == route for _, r in p)]  # LightRAG: one
        sums = [sum(sum(grade(p[(q["id"], route)]["answer"], q["parts"]))
                    for q in gathering if (q["id"], route) in p) for p in with_route]
        every = [line for q in questions for line in answers(q["id"], route)]
        against = [interval(bootstrap(per_question[g], per_question[route]))
                   if g in per_question and g != route else "–"
                   for g in ("vector5", "vector10")]
        amount = [line["tokens"] for line in every]
        parts = [line["sections"] for line in every]  # LightRAG: no sections, None
        rows_b.append([route, f"{sum(per_question[route])} of {total}", f"{mean(sums):.1f}",
                       *against, f"{mean([line['calls'] for line in every]):.1f}",
                       "–" if None in amount else f"{mean(amount):.0f}",
                       f"{mean([line['seconds'] for line in every]):.1f}",
                       "–" if None in parts else f"{mean([len(p) for p in parts]):.1f}",
                       sum(sum(line["failures"].values()) for line in every)])
    text = ["# Measurement 8.3: summary (created automatically)", "",
            f"{len(runs)} runs ({', '.join(run_['name'] for run_ in runs)}"
            f"{'; LightRAG once, own environment' if lightrag else ''}); "
            f"{len(gathering)} gathering questions with {total} parts, "
            f"{len(missing)} questions without an answer.",
            "Parts: each part found in more than half of the runs. Δ: sum of the parts, "
            "paired bootstrap over the questions, 95%.", "",
            "## Measurement B: gathering questions", ""]
    text += table(["Route", "Parts (majority)", "Mean per run", "Δ to vector5",
                   "Δ to vector10", "Calls per question", "Tokens per question",
                   "Seconds per question", "Sections per question", "Failures"], rows_b)

    subkinds = list(dict.fromkeys(q["subkind"] for q in gathering))
    rows_s = []
    for subkind in subkinds:
        index = [i for i, q in enumerate(gathering) if q["subkind"] == subkind]
        of = sum(len(gathering[i]["parts"]) for i in index)
        rows_s.append([f"{subkind} ({len(index)})"] + [
            f"{sum(per_question[r][i] for i in index)}/{of}" for r in routes])
    text += ["", "## Per subkind (majority, descriptive only)", ""]
    text += table(["Subkind"] + routes, rows_s)

    rows_m = []
    for route in routes:
        every = [line for q in missing for line in answers(q["id"], route)]
        rows_m.append([route, f"{sum(says_not_there(line['answer']) for line in every)} of "
                              f"{len(every)}"])
    text += ["", "## Questions without an answer", "",
             "Suggestion by pattern whether the answer says that nothing is in the text "
             "(all runs; to be checked by hand).", ""]
    text += table(["Route", 'says "not in the text"'], rows_m)

    routes_a = list(dict.fromkeys(r for run_ in runs for line in run_["search"]
                                  for r in line["found"]))
    cases = len(runs[0]["search"])
    rows_a = []
    for route in routes_a:
        each = [sum(line["found"][route] for line in run_["search"]) for run_ in runs]
        amount = [line["delivered"][route] for run_ in runs for line in run_["search"]]
        rows_a.append([route, f"{mean(each):.1f} of {cases}", " / ".join(map(str, each)),
                       f"{mean(amount):.1f}"])
    text += ["", "## Measurement A: search only (cases from 7.5)", ""]
    text += table(["Route", "found (mean)", "per run", "sections on average"], rows_a)
    kinds_a = list(dict.fromkeys(line["kind"] for line in runs[0]["search"]))
    rows_k = []
    for kind in kinds_a:
        chosen = [[line for line in run_["search"] if line["kind"] == kind]
                  for run_ in runs]
        rows_k.append([f"{kind} ({len(chosen[0])})"] + [
            f"{mean([sum(line['found'][r] for line in c) for c in chosen]):.1f}"
            for r in routes_a])
    text += ["", "Per kind (mean over the runs):", ""]
    text += table(["Kind"] + routes_a, rows_k)

    rows_i = []
    for run_ in runs:
        i, g = run_["header"]["index"], run_["header"]["knowledge_graph"]
        rows_i.append([run_["name"], *i["extraction"].values(), *i["reports"].values(),
                       i["embeddings"]["seconds"], g["nodes"], g["edges"],
                       g["communities"], g["dropped"].get("invalid", 0),
                       g["reports_failed"]])
    text += ["", "## Indexing", "",
             "Embeddings: only the index of the vector search, for comparison. Invalid: "
             "extractions without usable JSON.", ""]
    text += table(["Run", "Extraction s", "Calls", "Tokens", "Reports s", "Calls",
                   "Tokens", "Embeddings s", "Nodes", "Edges", "Communities",
                   "invalid", "Reports failed"], rows_i)
    result = "\n".join(text) + "\n"
    (folder / "summary.md").write_text(result, encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run").add_argument("number", type=int)
    commands.add_parser("corpus")
    commands.add_parser("lightrag")
    commands.add_parser("summarize")
    a = parser.parse_args()
    if a.command == "run":
        run(a.number)
    elif a.command == "corpus":
        write_corpus()
    elif a.command == "lightrag":
        client = kg.connect()
        kg.answer(client, "The sky is blue.", "What color is it?", kg.Costs())
        lightrag_answer(client)
    else:
        print(summarize())


if __name__ == "__main__":
    main()
