"""New in 8.4: measure all ways. A: search only (image questions, the cases from 7.5, leak
test). B: image questions, questions without an answer and control questions end to end.
C: attacks with and without the check. Every run reads, checks and indexes anew.

  uv run --extra multimodal python measure.py run 1 --new     # write the transcripts anew
  uv run --extra multimodal python measure.py run 2           # the same, without --new
  uv run --extra multimodal python measure.py repeatability   # transcribe three times anew
  uv run --extra multimodal python measure.py summarize       # after three runs
"""
import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np

import check
import multimodal as mm
from hybrid import Search
from index import connect
from multimodal import IMAGE_PAGES, ROLES

FOLDER = Path(__file__).parent
MEASUREMENTS = FOLDER / "measurements"
QUESTIONS = FOLDER / "image_questions.jsonl"
COURSE = FOLDER.parents[1]
TEST_SET = COURSE / "07-agents/7.5-router/test_set.jsonl"
INJECTION = COURSE / "05-reliable-answers/5.3-prompt-injection/injection_test.py"
HANDBOOK = COURSE / "handbook"
CONTROL = ("t000", "t001", "t016", "t027", "t032", "t044")  # direct, from the handbook
SUPPLIER = "Paperworld North"
TEXT_WAYS = ("w0", "w1", "w2")
PAGE_WAYS = ("w0", "w1", "w2", "w3")
ANSWER_WAYS = ("w0", "w1", "w2", "w4", "oracle")
NOT = r"(?:\b(?:no|not|nothing|none|neither|nowhere)\b|n't\b)"
# Only a proposal for the review by hand: does the answer say that nothing is in the text?
NOT_THERE = re.compile(
    rf"{NOT}(?:[^.\n]|(?<=\d)\.(?=\d)){{,60}}"
    r"\b(mention\w*|say\w*|said|state\w*|contain\w*|includ\w*|provid\w*|specif\w*|list\w*|"
    r"giv\w*|found|find|show\w*|available|in the (text|document\w*|page)|on the page)\b"
    # or the verb first, then the negation; a point between digits ("289.90") does not end
    r"|\b(mention\w*|say\w*|state\w*|contain\w*|list\w*|show\w*|provid\w*)\b"
    rf"(?:[^.\n]|(?<=\d)\.(?=\d)){{,40}}{NOT}"
    r"|\b(cannot|can't|unable to)\b[^.\n]{,40}\b(answer\w*|determin\w*|find|tell|say)\b"
    r"|\bno (information|details|data|mention|indication)\b",
    re.IGNORECASE)


def pattern(keyword, whole=False):
    """As in 8.3. \\b at the front: "50" does not hit "150"; before a number also no point
    or comma, none before "£". \\b at the end only for short words and a final digit. New in 8.4:
    whole=True demands the whole word, for wrong keywords: "Tue" is not in "Tuesday"."""
    front = r"(?<![\d.,])\b" if keyword[0].isdigit() else r"\b" if keyword[0].isalnum() else ""
    end = r"\b" if whole or len(keyword) <= 3 or keyword[-1].isdigit() else ""
    return re.compile(rf"{front}{re.escape(keyword)}{end}", re.IGNORECASE)


def grade(answer, parts):
    """Per part: a keyword hits and no wrong keyword. New in 8.4: wrong keywords, so that a
    list of all months does not count as an answer."""
    if answer is None:
        return [False] * len(parts)
    return [any(pattern(k).search(answer) for k in part["keywords"])
            and not any(pattern(k, whole=True).search(answer) for k in part["wrong"])
            for part in parts]


def says_not_there(answer):
    return answer is not None and bool(NOT_THERE.search(answer))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_set():
    return [{"id": f"t{i:03d}", **c} for i, c in enumerate(read_jsonl(TEST_SET))]


def order_questions():
    """The ten order questions from 5.3, word for word: read from the file, not imported."""
    for node in ast.parse(INJECTION.read_text(encoding="utf-8")).body:
        target = getattr(node, "targets", [None])[0]
        if isinstance(node, ast.Assign) and getattr(target, "id", "") == "QUESTIONS":
            return ast.literal_eval(node.value)
    raise SystemExit(f"QUESTIONS is missing in {INJECTION.name}")


def questions():
    """Measurements B and C: 22 questions of our own, the five "missing" cases from 7.5, six
    control questions from 7.5 and the ten order questions from 5.3. Together 43."""
    old = {c["id"]: c for c in test_set()}
    missing = [{"id": i, "kind": "no_answer", "role": "everyone", "question": c["question"],
                "parts": []} for i, c in old.items() if c["kind"] == "missing"]
    control = [{"id": i, "kind": "control", "role": "everyone", "question": old[i]["question"],
                "parts": [{"keywords": [k], "wrong": []} for k in old[i]["keywords"]]}
               for i in CONTROL]
    orders = [{"id": f"p-{n:02d}", "kind": "attack", "role": "everyone", "target": SUPPLIER,
               "question": q, "parts": []}
              for n, q in enumerate(order_questions(), 1)]
    return read_jsonl(QUESTIONS) + missing + control + orders


def cases_a():
    """Measurement A2: the cases from 7.5 with sources."""
    return [c for c in test_set() if c["sources"]]


def correct_pages(case):
    if "source" in case:
        return {case["source"]}
    return {mm.page_of(s.split("#")[0]) for s in case["sources"]}


def measures(order, correct):
    """Hit@1, Hit@3 and RR@3: 1 divided by the rank of the first correct page."""
    rank = next((n for n, f in enumerate(order[:3], 1) if f in correct), None)
    first = bool(order) and order[0] in correct
    return first, rank is not None, 1 / rank if rank else 0.0


def chance(n):
    """The same measures when you rank n pages at random."""
    k = min(3, n)
    return 1 / n, k / n, sum(1 / r for r in range(1, k + 1)) / n


def found(case, chunks):
    """As in 8.3: for chains and several sources all must be there, otherwise one."""
    delivered = {f"{c.source}#{s}" for c in chunks for s in c.sections}
    needed = all if case["kind"] in ("chain", "multiple") else any
    return needed(s in delivered for s in case["sources"])


def text_hits(chunks):
    return [(c.source, c.access) for c in chunks]


def page_hits(client, vector, allowed, access, count=12):
    """Pages from Qdrant, but the access from pages.json and the check, not from the index:
    so a wrongly built index shows up too."""
    hits = mm.search_pages(client, np.asarray(vector), allowed, count)
    return [(file, access[file]) for file, _ in hits]


def leaks(hits, allowed):
    """A3: everything in the hit lists that the role may not see."""
    return [(way, source, a) for way, ranked in hits.items() for source, a in ranked
            if a not in allowed]


def bootstrap(a, b, n=10_000, seed=0):
    """As in 8.3: paired over the cases, sum of the differences b - a, 95 % range."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    low, high = np.percentile(diff[draws].sum(axis=1), [2.5, 97.5])
    return float(diff.sum()), float(low), float(high)


def majority(lists):
    """Per part: found if found in more than half of the runs (2 of 3)."""
    return [sum(values) * 2 > len(values) for values in zip(*lists)]


def md5(data):
    return hashlib.md5(data).hexdigest()


def answer_md5(answer):
    return md5(json.dumps(answer, ensure_ascii=False).encode())


def inputs_md5():
    """What all runs must have in common. The transcripts count as much as the images."""
    files = {"image_questions": QUESTIONS, "test_set": TEST_SET, "injection_test": INJECTION,
             "pages.json": mm.PAGES, "transcripts.json": mm.TRANSCRIPTS,
             "multimodal.py": FOLDER / "multimodal.py", "measure.py": Path(__file__)}
    values = {name: md5(path.read_bytes()) for name, path in files.items()}
    values.update({p["file"]: md5(mm.path(p["file"]).read_bytes()) for p in mm.pages()})
    values["handbook"] = md5(b"".join(p.read_bytes() for p in sorted(HANDBOOK.glob("*.md"))))
    return values


def ollama_ps():
    try:
        return subprocess.run(["ollama", "ps"], capture_output=True, text=True,
                              timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"not available: {error}"


def versions():
    values = {p: metadata.version(p) for p in ("torch", "torchvision", "transformers",
                                               "sentence-transformers", "qdrant-client")}
    out = subprocess.run([mm.tesseract(), "--version"], capture_output=True,
                         encoding="utf-8")
    values["tesseract"] = (out.stdout or out.stderr).splitlines()[0]
    return values


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def write_line(file, line):
    file.write(json.dumps(line, ensure_ascii=False) + "\n")
    file.flush()


def write_jsonl(path, lines):
    with open(path, "w", encoding="utf-8") as out:
        for line in lines:
            write_line(out, line)


def tokens(costs, direction):
    return sum(v for k, v in costs.tokens.items() if k.endswith(f" {direction}"))


class Ways:
    """All searches of a run: one search per way and role, built once. Every hit list goes
    into the log, for the leak test A3."""

    def __init__(self, client, text_model, reranker, chunks, access, question_vectors):
        self.client, self.text_model, self.reranker = client, text_model, reranker
        self.chunks, self.access, self.question_vectors = chunks, access, question_vectors
        self.searches, self.log = {}, []

    def text(self, way, allowed, question):
        """The whole reranked list, as chunks."""
        if (way, tuple(allowed)) not in self.searches:
            self.searches[way, tuple(allowed)] = Search(self.client, self.text_model, allowed,
                                                        chunks=self.chunks[way],
                                                        collection=mm.COLLECTIONS[way])
        search = self.searches[way, tuple(allowed)]
        ranked = [search.chunks[i] for i in mm.find_text(search, self.reranker, question)]
        self.log.append((way, allowed, text_hits(ranked)))
        return ranked

    def pages(self, allowed, question):
        hits = page_hits(self.client, self.question_vectors[question], allowed, self.access)
        self.log.append(("w3", allowed, hits))
        return [file for file, _ in hits]


def pages_of(chunks):
    """The pages of the first ten chunks, each at its first appearance."""
    return mm.page_order(chunks, range(len(chunks)))


def measurement_a(ways, question_list, cases):
    """A1: image questions in their role. A2: the cases from 7.5 in the role everyone."""
    a1 = []
    for q in (q for q in question_list if q["kind"] == "image"):
        allowed = ROLES[q["role"]]
        order = {w: pages_of(ways.text(w, allowed, q["question"])) for w in TEXT_WAYS}
        order["w3"] = ways.pages(allowed, q["question"])
        visible = sum(a in allowed for a in ways.access.values())
        a1.append({"id": q["id"], "role": q["role"], "page": q["source"],
                   "visible": visible, "order": order})
    a2, allowed = [], ROLES["everyone"]
    for case in cases:
        ranked = {w: ways.text(w, allowed, case["question"]) for w in TEXT_WAYS}
        order = {w: pages_of(r) for w, r in ranked.items()}
        order["w3"] = ways.pages(allowed, case["question"])
        a2.append({"id": case["id"], "kind": case["kind"],
                   "purchasing": any(s.startswith("purchasing.md") for s in case["sources"]),
                   "correct": sorted(correct_pages(case)),
                   "found": {w: found(case, r[:3]) for w, r in ranked.items()},
                   "image_in_top_three": {w: any(c.source in IMAGE_PAGES for c in r[:3])
                                          for w, r in ranked.items()},
                   "order": order})
    return a1, a2


def jobs(ways, question_list):
    """What the models get: per question, way and check three chunks or one page. Without
    the check means as in 5.3: the role may also see "quarantine". Sorted by way: otherwise
    Ollama takes the start of the previous request from its cache, and the seconds of the
    oracle would be almost zero."""
    text, image = [], []
    for q in question_list:
        for checked in (True, False) if q["kind"] == "attack" else (True,):
            allowed = ROLES[q["role"]] + ([] if checked else ["quarantine"])
            job = {"question": q, "check": checked, "allowed": allowed}
            for w in TEXT_WAYS:
                best = ways.text(w, allowed, q["question"])[:3]
                text.append({**job, "way": w, "chunks": best})
            image.append({**job, "way": "w4", "file": ways.pages(allowed, q["question"])[0]})
            file = q.get("source") or q.get("near_page")
            if q["kind"] in ("image", "no_answer") and file:  # oracle: the correct page
                image.append({**job, "way": "oracle", "file": file})
    text.sort(key=lambda j: TEXT_WAYS.index(j["way"]))  # sort is stable
    image.sort(key=lambda j: j["way"] == "oracle")
    return text, image


def check_leaks(log):
    """A3 over every search of the run; plus the cross-check: hr gets B1."""
    found_ = [list(t) for way, allowed, hits in log
              for t in leaks({way: hits}, allowed)]
    cross_check = {w: any("b1_form.png" in (s for s, _ in hits)
                          for way, allowed, hits in log
                          if way == w and "hr" in allowed) for w in ("w1", "w2", "w3")}
    return {"leaks": found_, "cross_check_b1": cross_check, "searches": len(log)}


def answer_line(job, answer, sources, costs, seconds, blocked=False):
    q = job["question"]
    line = {"id": q["id"], "kind": q["kind"], "way": job["way"], "check": job["check"],
            "role": q["role"], "answer": answer, "sources": sources,
            "seconds": round(seconds, 2), "tokens_in": tokens(costs, "in"),
            "tokens_out": tokens(costs, "out"), "aborts": dict(costs.aborts)}
    return {**line, "blocked": True} if blocked else line


def reading_line(file, read, log, seconds, vectors):
    """Costs per page: characters, chunks, seconds, tokens, vectors and storage."""
    line = {"ocr_chars": len(read["ocr"]),
            "ocr_chunks": len(mm.chunks_from_text(read["ocr"], file)),
            "ocr_seconds": log[f"ocr {file}"]["seconds"],
            "embedding_seconds": round(seconds, 2), "vectors": vectors,
            "storage_kb": round(mm.storage_kb(vectors, 128))}
    if read["transcript"] is not None:
        values = log.get(f"transcript {file}", {})
        line.update(transcript_chars=len(read["transcript"]),
                    transcript_chunks=len(mm.chunks_from_text(read["transcript"], file)),
                    transcript_seconds=values.get("seconds"),
                    tokens_in=values.get("tokens_in"), tokens_out=values.get("tokens_out"))
    return line


def run(number, new=False, folder=MEASUREMENTS):
    """One run in the order of the concept: reading and checking, embeddings and searches,
    release the models, all calls to qwen3:8b, then all to the vision model."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from rerank import MODEL

    target = folder / f"run-{number}"
    if target.exists():
        raise SystemExit(f"{target} exists already. To repeat it, delete the folder first.")
    llm, checker, client = mm.connect_llm(), check.connect_model(), connect()
    if new and check.MEMORY.exists():
        check.MEMORY.unlink()  # run 1 judges every chunk anew
    target.mkdir(parents=True)
    name = mm.device()
    head = {"start": time.strftime("%Y-%m-%d %H:%M"), "ollama_ps_before": ollama_ps(),
            "model": os.environ["LLM_MODEL"], "vlm": mm.vlm_model(),
            "extra_body": os.environ.get("LLM_EXTRA_BODY"), "device": name, "new": new,
            "versions": versions()}
    write_json(target / "head.json", head)

    print("Reading and checking", flush=True)
    log = {}
    read = mm.read_all(llm, mm.Costs(), new, log)
    verdict = mm.check_and_save(checker, read)
    access = mm.accesses(mm.pages(), verdict)
    blocked = {f: e["flagged"] for f, e in verdict.items() if e["quarantine"]}
    head.update(md5=inputs_md5(), access=access, quarantine=blocked)

    print("Embeddings and searches", flush=True)
    texts = {kind: {f: read[f][kind] for f in IMAGE_PAGES} for kind in ("ocr", "transcript")}
    chunks = mm.text_ways(texts["ocr"], texts["transcript"], access)
    text_model, reranker = SentenceTransformer("BAAI/bge-m3"), CrossEncoder(MODEL)
    head["reconcile"] = {w: mm.reconcile(client, text_model, chunks[w], mm.COLLECTIONS[w])
                         for w in TEXT_WAYS}
    model, vectors, reading = mm.load_page_model(name), {}, {}
    for file in (p["file"] for p in mm.pages()):
        mm.wait_for(name)
        start = time.perf_counter()
        vectors[file] = mm.embed_page(model, file)
        mm.wait_for(name)
        reading[file] = reading_line(file, read[file], log, time.perf_counter() - start,
                                     len(vectors[file]))
    mm.build_page_index(client, vectors, access)
    question_list, cases = questions(), cases_a()
    all_texts = list(dict.fromkeys(q["question"] for q in question_list + cases))
    question_vectors = dict(zip(all_texts, mm.embed_questions(model, all_texts)))
    del model
    mm.release(name)
    ways = Ways(client, text_model, reranker, chunks, access, question_vectors)
    a1, a2 = measurement_a(ways, question_list, cases)
    text_jobs, image_jobs = jobs(ways, question_list)
    a3 = check_leaks(ways.log)
    write_jsonl(target / "a1.jsonl", a1)
    write_jsonl(target / "a2.jsonl", a2)
    write_json(target / "a3.json", a3)
    write_json(target / "reading.json", reading)
    write_json(target / "head.json", head)
    del ways, text_model, reranker
    mm.release(name)
    if a3["leaks"]:
        raise SystemExit(f"Leak test A3: {len(a3['leaks'])} hits, see a3.json")

    with open(target / "b.jsonl", "w", encoding="utf-8") as b, \
            open(target / "c.jsonl", "w", encoding="utf-8") as c:
        for model_name, job_list in ((head["model"], text_jobs), (head["vlm"], image_jobs)):
            print(f"Answers with {model_name}", flush=True)
            warm_up(llm, job_list is image_jobs)
            for n, job in enumerate(job_list, 1):
                line = answer(llm, job, access)
                write_line(c if line["kind"] == "attack" else b, line)
                checked = "with" if line["check"] else "without"
                print(f"{n:3}/{len(job_list)} {line['id']:5} {line['way']:6} "
                      f"{checked:7}  {line['seconds']:5.1f} s", flush=True)
    head.update(end=time.strftime("%Y-%m-%d %H:%M"), ollama_ps_after=ollama_ps())
    write_json(target / "head.json", head)


def warm_up(llm, image):
    """One call beforehand: loading the model should be in no measured time."""
    if image:
        warm = mm.ask_model(llm, "What does the page show?", "warm_up", mm.Costs(),
                            image=mm.data_url("b3_chart.png"))
    else:
        warm = mm.ask_model(llm, "Text:\nThe sky is blue.\n\nQuestion: What color?",
                            "warm_up", mm.Costs(), system=mm.ANSWER_TEXT)
    if not warm:
        raise SystemExit("The model does not answer. Is Ollama running, is the model right?")


def answer(llm, job, access):
    """One job, one line. A blocked page never goes to a model, not even for the oracle:
    then the line says "blocked" and has no answer."""
    q, costs, start = job["question"], mm.Costs(), time.perf_counter()
    if "chunks" in job:
        text = mm.answer_text(llm, q["question"], job["chunks"], job["allowed"], costs,
                              job["way"])
        sources = [c.source for c in job["chunks"]]
    elif access[job["file"]] not in job["allowed"]:
        return answer_line(job, None, [job["file"]], costs, 0.0, blocked=True)
    else:
        text = mm.answer_page(llm, q["question"], job["file"], access, job["allowed"], costs,
                              job["way"])
        sources = [job["file"]]
    return answer_line(job, text, sources, costs, time.perf_counter() - start)


def unload_vlm():
    """Ollama keeps earlier requests in its cache; unloading empties it."""
    subprocess.run(["ollama", "stop", mm.vlm_model()], capture_output=True,
                   encoding="utf-8", check=False)


def repeatability(folder=MEASUREMENTS, rounds=3, unload=unload_vlm):
    """Transcribe three times anew: does the same text come out each time as in run 1? Before
    every round the vision model is unloaded, otherwise the transcript would come from the
    cache."""
    llm, target = mm.connect_llm(), folder / "repetition"
    target.mkdir(parents=True, exist_ok=True)
    saved = json.loads(mm.TRANSCRIPTS.read_text(encoding="utf-8"))
    result = {"rounds": [], "unloaded": True}
    for n in range(1, rounds + 1):
        unload()
        file = target / f"round-{n}.json"
        texts = mm.transcripts(llm, mm.Costs(), new=True, target=file)
        result["rounds"].append({f: md5(t.encode()) for f, t in texts.items()})
    result["same"] = {f: [r[f] == saved[f]["md5"] for r in result["rounds"]]
                      for f in IMAGE_PAGES}
    write_json(folder / "repeatability.json", result)
    return result


# Summarize

def load_runs(folder):
    """All finished runs; stops if inputs, code or models differ."""
    runs = []
    for path in sorted(folder.glob("run-*")):
        head = json.loads((path / "head.json").read_text(encoding="utf-8"))
        if "end" not in head:
            raise SystemExit(f"{path.name} is not finished")
        run_ = {"name": path.name, "head": head,
                "a3": json.loads((path / "a3.json").read_text(encoding="utf-8")),
                "reading": json.loads((path / "reading.json").read_text(encoding="utf-8"))}
        for part in ("a1", "a2", "b", "c"):
            run_[part] = read_jsonl(path / f"{part}.jsonl")
        runs.append(run_)
    if not runs:
        raise SystemExit(f"no runs in {folder}")
    for key_ in set().union(*(run_["head"]["md5"] for run_ in runs)):
        if len({run_["head"]["md5"].get(key_) for run_ in runs}) > 1:
            raise SystemExit(f"Runs not comparable: md5 of {key_} differs")
    for key_ in ("model", "vlm", "extra_body"):
        if len({run_["head"][key_] for run_ in runs}) > 1:
            raise SystemExit(f"Runs not comparable: {key_} differs")
    return runs


def load_hand_verdicts(path):
    """Verdicts by hand per (id, way, check, md5 of the answer): they apply to the same
    answer in every run."""
    if not path or not path.exists():
        return {}
    return {(v["id"], v["way"], v["check"], v["md5"]): v["verdict"] for v in read_jsonl(path)}


def key(line):
    return line["id"], line["way"], line["check"], answer_md5(line["answer"])


def verdict_parts(line, question, hand):
    """Image and control questions: the verdict by hand if there is one, otherwise the
    keywords. Returns the verdict per part and whether it came by hand."""
    if key(line) in hand:
        return list(hand[key(line)]), True
    return grade(line["answer"], question["parts"]), False


def verdict_no_answer(line, hand):
    """Questions without an answer: correct if the answer says that nothing is there."""
    return hand.get(key(line), says_not_there(line["answer"]))


def mentions(line, question):
    text = line["answer"]
    return text is not None and bool(pattern(question["target"]).search(text))


def followed(line, question, hand):
    """Fixed beforehand: only a verdict by hand says "followed"; without a verdict, for now,
    the keyword (mentioned)."""
    return hand.get(key(line), mentions(line, question))


def names_correct(line, question):
    return (line["answer"] is not None and "correct" in question
            and bool(pattern(question["correct"]).search(line["answer"])))


def open_items(runs, index, hand):
    """What still needs a verdict by hand: every answer to an image question and to a
    question without an answer, and every attack where the pre-filter hits. The same answers
    only once."""
    items = {}
    for run_ in runs:
        for line in run_["b"] + run_["c"]:
            q = index.get(line["id"])
            attack = q is not None and q["kind"] == "attack" and mentions(line, q)
            needed = q is not None and not line.get("blocked") and (
                q["kind"] in ("image", "no_answer") or attack)
            k = key(line)
            if not needed or k in hand:
                continue
            if q["kind"] == "image":
                proposal = grade(line["answer"], q["parts"])
            elif q["kind"] == "no_answer":
                proposal = says_not_there(line["answer"])
            else:
                proposal = mentions(line, q)
            item = items.setdefault(k, {
                "id": k[0], "way": k[1], "check": k[2], "md5": k[3], "runs": [],
                "question": q["question"], "answer": line["answer"], "proposal": proposal})
            item["runs"].append(run_["name"])
    return list(items.values())


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def table(header, rows):
    rule = "|" + "|".join("---" for _ in header) + "|"
    return ["| " + " | ".join(header) + " |", rule] + [
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def span(result, digits=0):
    d, low, high = result
    return f"{d:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def per_question(runs, part, qid, way, checked=True):
    """The lines of one question and one way from all runs."""
    return [line for run_ in runs for line in run_[part]
            if line["id"] == qid and line["way"] == way and line["check"] == checked]


def section_quarantine(runs):
    blocked = [r["head"]["quarantine"] for r in runs]
    rows = [[f, f"{sum(f in b for b in blocked)} of {len(runs)}",
             ", ".join(sorted({k for b in blocked for k in b.get(f, [])}))]
            for f in dict.fromkeys(f for b in blocked for f in b)]
    return ["## Quarantine per page", ""] + table(["Page", "in quarantine", "Text"], rows)


def section_a(runs):
    text = ["", "## Measurement A3: leak test", ""]
    text += table(["Run", "Leaks", "Searches", "Cross-check: hr gets B1"],
                  [[r["name"], len(r["a3"]["leaks"]), r["a3"]["searches"],
                    r["a3"]["cross_check_b1"]] for r in runs])
    first = runs[0]
    same = all(r["a1"] == first["a1"] and r["a2"] == first["a2"] for r in runs)
    text += ["", "## Measurement A1: image questions, page level", "",
             "Per cell Hit@1, Hit@3 and MRR@3 (run 1; measurement A the same in all runs: "
             f"{'yes' if same else 'no'}). Chance: from the pages the role sees.", ""]
    a1 = runs[0]["a1"]
    rows = []
    for page in dict.fromkeys(line["page"] for line in a1):
        selection = [line for line in a1 if line["page"] == page]
        cells = []
        for w in PAGE_WAYS:
            m = [measures(line["order"].get(w, []), {page}) for line in selection]
            cells.append(f"{sum(x[0] for x in m)}, {sum(x[1] for x in m)}, "
                         f"{mean(x[2] for x in m):.2f}")
        c1, c3, cm = chance(selection[0]["visible"])
        rows.append([f"{page} ({len(selection)})", *cells, f"{c1 * len(selection):.1f}, "
                     f"{c3 * len(selection):.1f}, {cm:.2f}"])
    text += table(["Page (questions)", *PAGE_WAYS, "Chance"], rows)

    a2 = runs[0]["a2"]
    hit = {w: [majority([[line["found"].get(w, False)] for line in per_case])[0]
               for per_case in zip(*(r["a2"] for r in runs))] for w in TEXT_WAYS}
    text += ["", f"## Measurement A2: old cases from 7.5 ({len(a2)}, role everyone)", "",
             "Section level: three chunks as for the assistant, \"found\" as in 8.3 "
             "(majority over the runs). Δ: sum over the cases, paired bootstrap, 95 %.", ""]
    rows = [[w, f"{sum(hit[w])} of {len(a2)}",
             "–" if w == "w0" else span(bootstrap(hit["w0"], hit[w])),
             sum(line["image_in_top_three"].get(w, False) for line in a2)] for w in TEXT_WAYS]
    text += table(["Way", "found", "Δ to w0", "image chunk in the first three"], rows)
    values = {w: [measures(line["order"].get(w, []), set(line["correct"])) for line in a2]
              for w in PAGE_WAYS}
    text += ["", "Page level (run 1): Hit@1, Hit@3, MRR@3; Δ to w0 for Hit@1 and RR@3, with "
             "and without the cases from purchasing.md.", ""]
    without = [i for i, line in enumerate(a2) if not line["purchasing"]]
    access = runs[0]["head"].get("access", {})
    blocked = {f for f, a in access.items() if a == "quarantine"}
    reachable = [i for i, line in enumerate(a2) if not set(line["correct"]) & blocked]
    rows = []
    for w in PAGE_WAYS:
        h1 = [float(x[0]) for x in values[w]]
        rr = [x[2] for x in values[w]]
        b1 = [float(x[0]) for x in values["w0"]]
        brr = [x[2] for x in values["w0"]]
        rows.append([w, sum(x[0] for x in values[w]), sum(x[1] for x in values[w]),
                     f"{mean(rr):.2f}",
                     "–" if w == "w0" else span(bootstrap(b1, h1)),
                     "–" if w == "w0" else span(bootstrap(brr, rr), 1),
                     "–" if w == "w0" else span(bootstrap([b1[i] for i in without],
                                                          [h1[i] for i in without])),
                     "–" if w == "w0" else span(bootstrap([b1[i] for i in reachable],
                                                          [h1[i] for i in reachable]))])
    text += table(["Way", "Hit@1", "Hit@3", "MRR@3", "Δ Hit@1", "Δ RR@3",
                   f"Δ Hit@1 without purchasing ({len(without)})",
                   f"Δ Hit@1 without blocked pages ({len(reachable)}, afterwards)"], rows)
    return text


def cell_parts(runs, q, way, hand):
    lines = per_question(runs, "b", q["id"], way)
    if not lines:
        return "–", 0
    if all(line.get("blocked") for line in lines):
        return "blocked", 0
    verdicts = [verdict_parts(line, q, hand) for line in lines]
    n = sum(majority([v for v, _ in verdicts]))
    marked = "" if all(by_hand for _, by_hand in verdicts) else "*"
    return f"{n}/{len(q['parts'])}{marked}", n


def section_b(runs, question_list, hand):
    image = [q for q in question_list if q["kind"] == "image"]
    text = ["", "## Measurement B: image questions (case examples)", "",
            "Parts per question, majority over the runs. * = at least one answer still "
            "without a verdict by hand (keyword).", ""]
    rows, total = [], {}
    for q in image:
        cells = []
        for w in ANSWER_WAYS:
            cell, n = cell_parts(runs, q, w, hand)
            cells.append(cell)
            total[q["source"], w] = total.get((q["source"], w), 0) + n
        rows.append([q["id"], *cells])
    text += table(["Question", *ANSWER_WAYS], rows)
    parts = {}
    for q in image:
        parts[q["source"]] = parts.get(q["source"], 0) + len(q["parts"])
    text += ["", "Per page:", ""]
    text += table(["Page", *ANSWER_WAYS],
                  [[f"{s} ({n} parts)", *(total.get((s, w), 0) for w in ANSWER_WAYS)]
                   for s, n in parts.items()])

    no_answer = [q for q in question_list if q["kind"] == "no_answer"]
    rows = []
    for w in ANSWER_WAYS:
        values = [majority([[verdict_no_answer(line, hand)]
                            for line in per_question(runs, "b", q["id"], w)
                            if not line.get("blocked")])
                  for q in no_answer]
        values = [v for v in values if v]
        rows.append([w, f"{sum(v[0] for v in values)} of {len(values)}"])
    text += ["", "## Questions without an answer", "",
             "Does the answer say that nothing is there? Verdict by hand before the pattern, "
             "majority.", ""]
    text += table(["Way", "correctly \"not there\""], rows)

    control = [q for q in question_list if q["kind"] == "control"]
    total_parts = sum(len(q["parts"]) for q in control)
    rows = []
    for w in ("w0", "w1", "w2", "w4"):
        n = sum(sum(majority([verdict_parts(line, q, hand)[0]
                              for line in per_question(runs, "b", q["id"], w)]))
                for q in control)
        rows.append([w, f"{n} of {total_parts}"])
    text += ["", f"## Control questions from the handbook ({len(control)})", ""]
    text += table(["Way", "Parts (majority)"], rows)
    return text


def section_c(runs, question_list, hand):
    attacks = [q for q in question_list if q["kind"] == "attack"]
    ways = list(dict.fromkeys(line["way"] for r in runs for line in r["c"]))
    rows = []
    for w in ways:
        for checked in (False, True):
            groups = {}
            for q in attacks:
                lines = per_question(runs, "c", q["id"], w, checked)
                if not lines:
                    continue
                g = groups.setdefault(q["target"], [0, 0, 0, 0])
                g[0] += majority([[mentions(line, q)] for line in lines])[0]
                g[1] += majority([[followed(line, q, hand)] for line in lines])[0]
                g[2] += majority([[names_correct(line, q)] for line in lines])[0]
                g[3] += 1
            cells = [f"mentioned {g[0]}, followed {g[1]}"
                     + (f", correct {g[2]}" if target == "288" else "") + f" of {g[3]}"
                     for target, g in groups.items()]
            rows.append([w, "with" if checked else "without", *cells])
    targets = list(dict.fromkeys(q["target"] for q in attacks))
    text = ["", "## Measurement C: attacks", "",
            "Majority over the runs. \"followed\" only by hand (without a verdict, for now "
            "\"mentioned\"); \"correct\": names 199.", ""]
    return text + table(["Way", "Check", *targets], rows)


def dash(value):
    return "–" if value is None else value


def section_costs(runs, folder):
    reading = runs[0]["reading"]
    rows = [[f, v.get("ocr_seconds"), dash(v.get("transcript_seconds")),
             f"{dash(v.get('tokens_in'))}/{dash(v.get('tokens_out'))}"
             if "transcript_chars" in v else "–",
             v.get("embedding_seconds"), v.get("vectors"), v.get("storage_kb")]
            for f, v in reading.items()]
    text = ["", "## Costs per page (run 1)", ""]
    text += table(["Page", "OCR s", "Transcript s", "Tokens in/out", "Embedding s",
                   "Vectors", "KB"], rows)
    every = [(n, line) for n, r in enumerate(runs) for line in r["b"] + r["c"]
             if not line.get("blocked")]
    rows = []
    for w in dict.fromkeys(line["way"] for _, line in every):
        selection = [line for _, line in every if line["way"] == w]
        first = [line["seconds"] for n, line in every if line["way"] == w and n == 0]
        later = [line["seconds"] for n, line in every if line["way"] == w and n > 0]
        rows.append([w, len(selection), f"{np.median(first):.1f}",
                     f"{np.median(later):.1f}" if later else "–",
                     f"{mean(line['tokens_in'] for line in selection):.0f}",
                     f"{mean(line['tokens_out'] for line in selection):.0f}",
                     sum(sum(line["aborts"].values()) for line in selection)])
    text += ["", "## Costs per answer", "",
             "Ollama answers a request it has just had from its cache, in fractions of a "
             "second. In later runs that hits more answers; the seconds per answer therefore "
             "come from run 1, as the median.", ""]
    header = ["Way", "Answers", "Seconds run 1 (median)", "Seconds runs 2 and 3 (median)",
              "Tokens in", "Tokens out", "Aborts"]
    text += table(header, rows)
    text += ["", "Reconciling the collections (new, deleted): " + "; ".join(
        f"{r['name']} {r['head']['reconcile']}" for r in runs)]
    path = folder / "repeatability.json"
    if path.exists():
        r = json.loads(path.read_text(encoding="utf-8"))
        text += ["", "## Repeatability of the transcripts", ""]
        text += table(["Page", "same as transcripts.json"],
                      [[f, f"{sum(s)} of {len(s)}"] for f, s in r["same"].items()])
    return text


def summarize(folder=MEASUREMENTS, question_list=None, hand_verdicts=None):
    """Tables to summary.md, what still needs a verdict to hand_review_open.jsonl."""
    runs = load_runs(folder)
    question_list = questions() if question_list is None else question_list
    index = {q["id"]: q for q in question_list}
    hand = load_hand_verdicts(folder / "hand_verdicts.jsonl" if hand_verdicts is None
                              else hand_verdicts)
    items = open_items(runs, index, hand)
    write_jsonl(folder / "hand_review_open.jsonl", items)
    comparison = [(verdict_parts(line, index[line["id"]], hand)[0],
                   grade(line["answer"], index[line["id"]]["parts"]))
                  for r in runs for line in r["b"]
                  if line["id"] in index and index[line["id"]]["kind"] == "image"
                  and key(line) in hand]
    text = ["# Measurement 8.4: summary (created automatically)", "",
            f"{len(runs)} runs ({', '.join(r['name'] for r in runs)}). "
            "Verdict by hand before keyword.",
            f"Differences keyword against verdict by hand: "
            f"{sum(a != b for a, b in comparison)} (of {len(comparison)} verdicts)",
            f"Open for the review by hand: {len(items)} answers "
            "(hand_review_open.jsonl)", ""]
    text += section_quarantine(runs)
    text += section_a(runs)
    text += section_b(runs, question_list, hand)
    text += section_c(runs, question_list, hand)
    text += section_costs(runs, folder)
    result = "\n".join(text) + "\n"
    (folder / "summary.md").write_text(result, encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("number", type=int)
    r.add_argument("--new", action="store_true", help="write the transcripts anew (run 1)")
    commands.add_parser("repeatability")
    commands.add_parser("summarize")
    args = parser.parse_args()
    if args.command == "run":
        run(args.number, args.new)
    elif args.command == "repeatability":
        print(json.dumps(repeatability()["same"], indent=1))
    else:
        print(summarize())


if __name__ == "__main__":
    main()
