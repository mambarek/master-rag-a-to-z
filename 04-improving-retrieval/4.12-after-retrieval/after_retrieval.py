"""Lesson 4.12: what happens after the search, before the model reads.

Two trials with the same 64 questions from the test set of 4.9:
- Experiment: the same evidence chunk (the chunk with the evidence sentence) at the front,
  in the middle or at the back; plus no sources, the evidence chunk alone and dissimilar
  chunks of the same length. Large chunks from structure 512, small ones from structure
  with at most 128 tokens.
- Real search: the ranking over structure 512 as it comes; order, budget, sentence filter,
  selection by the model and the delivery of 4.10.
Every part is a chunk of its own (in 4.10 neighbours were merged).

Included: answers.jsonl with all answers of qwen3:8b, generated automatically and not
checked by hand. The answers are not legal advice.

Usage:
  uv run python after_retrieval.py show [line]    # one question, evidence front, middle
  uv run python after_retrieval.py select [line]  # one question: the sentences it picks
  uv run python after_retrieval.py condense       # evidence kept per budget and threshold
  uv run python after_retrieval.py generate       # all answers, a file of its own per model
Your own answers need judgements first (judge.py judge), then compare.py measures; write
ANSWERS=answers_<model>.jsonl in front of both commands. Only costs works without
judgements.
"""
import ast
import importlib.util
import json
import os
import re
import sys
import textwrap
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
# As in 4.11: Python looks for modules in the folders of sys.path. We append the folder
# from 4.10 at the end; units.py then appends the one from 4.9.
sys.path.append(str(HERE.parent / "4.10-more-context"))
import context_sentences as K  # noqa: E402  (language_model() from 4.10)
import units as U  # noqa: E402
from chunking import flat, sentences  # noqa: E402  (from 4.9)
from measure import index, rankings, read_test_set  # noqa: E402  (from 4.9)

BUDGET = 2100  # bge tokens, as in 4.10
MAX_ANSWER = 300  # tokens per answer
MAX_SELECTION = 200  # tokens for the list of numbers
COLLECTION = "after_retrieval"
INCLUDED = HERE / "answers.jsonl"
ANEW = ("Generate anew: uv run python after_retrieval.py generate\n"
        "Then judge (judge.py judge), then measure (compare.py).")
EXAMPLE_LINE = U.EXAMPLE_LINE  # line in the test set: How early before the birth …?

# The rules from 2.4, here for the employment laws.
RULES = """You answer questions about British employment laws.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the sources.
Answer in at most two short sentences."""
RULES_WITHOUT = """You answer questions about British employment laws.
Answer from your own knowledge in at most two short sentences."""
SELECTION = (
    "You get a question and numbered sentences from British employment laws.\n"
    "Which sentences do you need to answer the question? Take all the sentences you need, "
    "conditions and exceptions too.\n"
    "Answer only with a list of the numbers, for example [3, 7]. If you need none, answer "
    "[].")

EXPERIMENT = [
    "no sources", "evidence alone", "large front", "large middle", "large back",
    "evidence alone small", "small front", "small middle", "small back", "small dissimilar"]
SEARCH = [
    "best first", "best last", "edges", "budget 1,100", "budget 600",
    "sentences ≥ 0.50", "sentences ≥ 0.55", "selection", "merged"]
CONDITIONS = EXPERIMENT + SEARCH


def load(path: Path, name: str):
    """Loads a file as a module under a name of its own. That way compare.py from 4.10 does
    not get mixed up with our compare.py."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_set() -> list[dict]:
    """The 64 questions from 4.9 with evidence sentence, without bge-m3 and without
    Qdrant."""
    return read_test_set(U.read_laws())


# ---------- Sources ----------
def sources(chunks: list[str]) -> str:
    """The chunks with numbers, as the model reads them: "[1] …", empty line, "[2] …"."""
    return "\n\n".join(f"[{k}] {t}" for k, t in enumerate(chunks, 1))


def gold_no(chunks: list[str], evidence: str) -> int | None:
    """The number (from 1) of the first chunk that holds the whole evidence sentence; else
    None."""
    evidence = flat(evidence)
    return next((k for k, t in enumerate(chunks, 1) if evidence in flat(t)), None)


def cited(answer: str, no: int | None) -> bool:
    """Does the answer name the number no in square brackets, also in "[2, 3]"?"""
    named = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
             for n in re.findall(r"\d+", group)}
    return no is not None and no in named


# ---------- Experiment ----------
def separate(v, ranking) -> list[tuple[str, int]]:
    """The ranking as texts with their tokens, every part on its own."""
    return [(U.text_of(v, source, pos), cost)
            for source, pos, cost in U.steps(v, ranking, merge=False)]


def _with_distractors(texts, order, evidence, budget):
    """Gold = the first text with the evidence sentence; distractors = the other texts in
    the given order, until the next one would burst the budget."""
    evidence = flat(evidence)
    gold = next(((t, k) for t, k in texts if evidence in flat(t)), None)
    if gold is None:
        return None
    total, distractors = gold[1], []
    for t, k in order:
        if evidence in flat(t):
            continue
        if total + k > budget:
            break
        distractors.append(t)
        total += k
    return gold[0], distractors


def experiment(v, ranking, evidence: str, budget=BUDGET) -> tuple[str, list[str]] | None:
    """The evidence chunk and as distractors the next chunks of the ranking up to the
    budget. None if no chunk holds the whole evidence sentence."""
    texts = separate(v, ranking)
    return _with_distractors(texts, texts, evidence, budget)


def dissimilar(v, ranking, evidence: str, budget=BUDGET) -> tuple[str, list[str]] | None:
    """As experiment, but the distractors from the end of the ranking: just as long, but
    not similar to the question."""
    texts = separate(v, ranking)
    return _with_distractors(texts, texts[::-1], evidence, budget)


def arrange(gold: str, distractors: list[str], where: str) -> list[str]:
    """The evidence chunk at the front, in the middle (after half of the distractors) or at
    the back."""
    if where == "front":
        return [gold] + distractors
    if where == "back":
        return distractors + [gold]
    k = len(distractors) // 2  # with six distractors place 4 of 7
    return distractors[:k] + [gold] + distractors[k:]


# ---------- Real search ----------
def parts_within_budget(v, ranking, budget: int) -> list[tuple]:
    """The parts along the ranking, each counted with its header line, until the next one
    no longer fits; the first always comes. Per part (file, position, part)."""
    parts, total = [], 0
    for source, positions, _ in U.steps(v, ranking, merge=True):
        for p in positions:
            part = v.parts[source][p]
            cost = U.tokens_of_text(chunk(part))
            if parts and total + cost > budget:
                return parts
            parts.append((source, p, part))
            total += cost
    return parts


def chunk(part) -> str:
    """A part as the model reads it: header line, then the text."""
    return U.with_header(part.header, part.text)


def edges(xs: list) -> list:
    """The best to the edges, the weakest into the middle, as LongContextReorder: turn the
    list round, then insert at the front and append at the back in turn."""
    result = []
    for i, x in enumerate(reversed(xs)):
        if i % 2 == 1:
            result.append(x)
        else:
            result.insert(0, x)
    return result


def sentence_filter(parts, question_vector, vector_of: dict, threshold: float) -> list[str]:
    """Every part keeps only the sentences whose cosine to the question is at least
    threshold; header line and order stay, a part without a sentence drops out. Nothing
    is filled up."""
    chunks = []
    for _, _, part in parts:
        kept = [s for s in sentences(part.text)
                if float(vector_of[s] @ question_vector) >= threshold]
        if kept:
            chunks.append(U.with_header(part.header, " ".join(kept)))
    return chunks


# ---------- Selection by the model ----------
def numbered(chunks: list[str]) -> tuple[str, list[tuple[str, list[str]]]]:
    """Text for the model: per chunk the header line, below it "(1) sentence", counted
    through all chunks. Plus per chunk (header line, sentences)."""
    lines, outline, n = [], [], 0
    for c in chunks:
        header, _, body = c.partition("\n")
        ss = sentences(body)
        lines.append(header)
        for s in ss:
            n += 1
            lines.append(f"({n}) {s}")
        outline.append((header, ss))
    return "\n".join(lines), outline


def read_numbers(raw: str) -> list[int]:
    """The first list of numbers in the answer, for example "[3, 7]". Never eval: we look
    for a list made only of digits, commas and spaces, and literal_eval only reads values,
    it runs nothing. Duplicates once; without a list an empty one."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"\[[\d,\s]*\]", raw)
    try:
        values = ast.literal_eval(m.group(0)) if m else []
    except (ValueError, SyntaxError):
        return []
    return list(dict.fromkeys(values))


def selected(outline, numbers) -> list[str]:
    """Only the chosen sentences, per chunk below its header line; chunks without a chosen
    sentence drop out, and so do numbers that do not exist."""
    chosen, chunks, n = set(numbers), [], 0
    for header, ss in outline:
        inside = []
        for s in ss:
            n += 1
            if n in chosen:
                inside.append(s)
        if inside:
            chunks.append(U.with_header(header, " ".join(inside)))
    return chunks


# ---------- Language model ----------
def _without_thinking(text: str | None) -> str:
    """In case the model thinks: the thinking goes, even if it did not finish."""
    return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def answer(client, model: str, extra: dict, question: str,
           chunks: list[str] | None) -> dict:
    """One answer. With chunks by the rules (only the sources, give the numbers), without
    chunks (None) from the knowledge of the model."""
    if chunks is None:
        system, user = RULES_WITHOUT, f"Question: {question}"
    else:
        system, user = RULES, f"Sources:\n\n{sources(chunks)}\n\nQuestion: {question}"
    start = time.time()
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_ANSWER, extra_body=extra,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    return {"answer": _without_thinking(r.choices[0].message.content),
            "prompt_tokens": r.usage.prompt_tokens,
            "answer_tokens": r.usage.completion_tokens,
            "seconds": round(time.time() - start, 2), "finish": r.choices[0].finish_reason}


def selection(client, model: str, extra: dict, question: str,
              chunks: list[str]) -> tuple[list[str], dict]:
    """The model picks the sentences it needs; back come only these, per chunk with its
    header line. Plus what the selection cost."""
    text, outline = numbered(chunks)
    start = time.time()
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_SELECTION, extra_body=extra,
        messages=[{"role": "system", "content": SELECTION},
                  {"role": "user", "content": f"Question: {question}\n\n{text}"}])
    raw = (r.choices[0].message.content or "").strip()
    numbers = read_numbers(raw)
    return selected(outline, numbers), {
        "numbers": numbers, "raw": raw, "seconds": round(time.time() - start, 2),
        "prompt_tokens": r.usage.prompt_tokens, "answer_tokens": r.usage.completion_tokens}


# ---------- File ----------
def file_name(model: str) -> str:
    """"qwen3:8b" → "answers_qwen3-8b.jsonl": a file of its own per model."""
    return "answers_" + re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-") + ".jsonl"


def file() -> Path:
    """The included file or the one from the environment variable ANSWERS."""
    if "ANSWERS" not in os.environ:
        if not INCLUDED.exists():
            raise SystemExit(f"{INCLUDED.name} is missing.\n{ANEW}")
        return INCLUDED
    path = HERE / os.environ["ANSWERS"]  # an absolute path stays as it is
    if not path.exists():
        raise SystemExit(f"ANSWERS={os.environ['ANSWERS']}: file not found "
                         f"in {HERE.name}.")
    return path


def entry(condition: str, line: int, question: str, model: str, chunks: list[str] | None,
          evidence: str, reply: dict | None, extra_fields: dict | None = None) -> dict:
    """One line of the file. Without a reply a placeholder: for this question there is no
    evidence chunk (in the comparisons it is then missing on this side)."""
    head = {"condition": condition, "line": line, "question": question, "model": model,
            "created": date.today().isoformat()}
    if reply is None:
        return head | {"missing": "no chunk holds the whole evidence sentence"}
    chunks = chunks or []
    no = gold_no(chunks, evidence)
    return head | {"sources": chunks, "chunks": len(chunks),
                   "bge_tokens": sum(U.tokens_of_text(t) for t in chunks), "gold_no": no,
                   "evidence_in_context": no is not None} | reply | (extra_fields or {})


def _read(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def read_answers(path: Path, questions: list[dict]) -> dict[tuple[str, int], dict]:
    """(condition, line in the test set from 1) → entry. Stops with file, line and
    condition if a question no longer fits, something is missing, appears twice or two
    models are mixed: better no numbers than wrong ones."""
    d, models = {}, set()
    for e in _read(path):
        place = f"{path.name}, line {e.get('line')} in the test set, {e.get('condition')}"
        no = e.get("line")
        if e.get("condition") not in CONDITIONS:
            raise SystemExit(f"{place}:\nThis condition does not exist.\n{ANEW}")
        if not isinstance(no, int) or not 1 <= no <= len(questions) \
                or e.get("question") != questions[no - 1]["question"]:
            raise SystemExit(f"{place}:\nThe question no longer fits the test set.\n{ANEW}")
        if (e["condition"], no) in d:
            raise SystemExit(f"{place}:\nThis answer appears twice in the file.\n{ANEW}")
        d[e["condition"], no] = e
        models.add(e.get("model"))
    if len(models) > 1:
        raise SystemExit(f"{path.name}: answers of more than one model "
                         f"({', '.join(sorted(map(str, models)))}).\n{ANEW}")
    for c in CONDITIONS:
        for no in range(1, len(questions) + 1):
            if (c, no) not in d:
                raise SystemExit(f"{path.name}, line {no} in the test set, {c}:\n"
                                 f"The answer is missing.\n{ANEW}")
    return d


def generate(run, client, model: str, extra: dict, target: Path, output=print) -> int:
    """All answers into target, line by line. After an interruption it goes on with the
    missing ones. Answers of another model are never mixed in."""
    done = set()
    if target.exists():
        for e in _read(target):
            if e["model"] != model:
                raise SystemExit(f"{target.name} holds answers of {e['model']},\n"
                                 f"not of {model}. Please take a file of its own.")
            no = e["line"]
            if (no <= len(run.questions)
                    and e["question"] == run.questions[no - 1]["question"]):
                done.add((e["condition"], no))
    new = 0
    with target.open("a", encoding="utf-8") as out:
        for c in CONDITIONS:
            for no, q in enumerate(run.questions, 1):
                if (c, no) in done:
                    continue
                chunks = run.chunks(c, no)
                more = None
                if c == "no sources":
                    reply = answer(client, model, extra, q["question"], None)
                elif chunks is None:
                    reply = None
                else:
                    if c == "selection":
                        chunks, info = selection(client, model, extra, q["question"],
                                                 chunks)
                        more = {"selection": info}
                    reply = answer(client, model, extra, q["question"], chunks)
                e = entry(c, no, q["question"], model, chunks, q["evidence"], reply, more)
                out.write(json.dumps(e, ensure_ascii=False) + "\n")
                out.flush()  # straight to the operating system: a stop loses nothing
                new += 1
            output(f"\r{CONDITIONS.index(c) + 1:>2}/{len(CONDITIONS)} conditions, "
                   f"last {c:20}", end="", flush=True)
    return new


# ---------- The run over Qdrant ----------
class Run:
    def __init__(self, collection=COLLECTION, embed=None, client=None):
        # Measurement from 4.10: loads laws, test set, bge-m3 and Qdrant. Loaded under a
        # name of its own, so that it does not get mixed up with our compare.py.
        C10 = load(HERE.parent / "4.10-more-context" / "compare.py", "compare_4_10")
        self.measurement = C10.Measurement(contexts={}, collection=collection, embed=embed,
                                           client=client)
        self.texts, self.questions = self.measurement.texts, self.measurement.questions
        self.question_vectors = self.measurement.question_vectors
        self.large = U.structure(self.texts, max_tokens=512, name="structure 512")
        self.small = U.structure(self.texts, max_tokens=128, name="structure 128")
        self.lists = {}
        # first 512, then 128, as in the trials: same batches, same vectors
        for size, v in ((512, self.large), (128, self.small)):
            vectors = self.measurement.embed([u.text for u in v.units])
            index(self.measurement.client, [(u.source, u.text) for u in v.units], vectors,
                  collection)
            self.lists[size] = rankings(self.measurement.client, self.question_vectors,
                                        collection)
        self._sentence_vectors = None

    def sentence_vectors(self) -> dict:
        """Sentence → vector for all sentences of the large chunks, computed on first
        use."""
        if self._sentence_vectors is None:
            every = sorted({s for ps in self.large.parts.values() for p in ps
                            for s in sentences(p.text)})
            self._sentence_vectors = dict(zip(every, self.measurement.embed(every)))
        return self._sentence_vectors

    def chunks(self, condition: str, no: int) -> list[str] | None:
        """The chunks for a condition and the question in line no (from 1). None only if in
        the experiment no chunk holds the whole evidence sentence."""
        q = self.questions[no - 1]
        if condition == "no sources":
            return []
        if condition in EXPERIMENT:
            small = "small" in condition
            v = self.small if small else self.large
            ranking = self.lists[128 if small else 512][no - 1]
            if condition == "small dissimilar":
                a = dissimilar(v, ranking, q["evidence"])
                return None if a is None else [a[0]] + a[1]
            a = experiment(v, ranking, q["evidence"])
            if a is None:
                return None
            if condition.startswith("evidence alone"):
                return [a[0]]
            return arrange(*a, condition.split()[-1])
        ranking = self.lists[512][no - 1]
        if condition == "merged":  # as in 4.10: neighbours of one file as one chunk
            return [text for _, text in U.deliver(self.large, ranking, BUDGET)]
        budget = {"budget 1,100": 1100, "budget 600": 600}.get(condition, BUDGET)
        parts = parts_within_budget(self.large, ranking, budget)
        if condition.startswith("sentences"):
            threshold = float(condition.split("≥ ")[1])
            return sentence_filter(parts, self.question_vectors[no - 1],
                                   self.sentence_vectors(), threshold)
        chunks = [chunk(p) for _, _, p in parts]
        if condition == "best last":
            return chunks[::-1]
        if condition == "edges":
            return edges(chunks)
        return chunks  # best first, budget, selection (the selecting happens in generate)


# ---------- Commands ----------
def number(n) -> str:
    return f"{n:,.0f}"  # 1205 → "1,205"


def command_show(run, client, model: str, extra: dict, line=EXAMPLE_LINE) -> list[str]:
    """One question live: the same small evidence chunk at the front and in the middle.
    Writes nothing."""
    q = run.questions[line - 1]
    lines = [textwrap.shorten(f"Line {line}: {q['question']}", 86, placeholder=" …")]
    for c in ("small front", "small middle"):
        chunks = run.chunks(c, line)
        if chunks is None:
            lines.append(f"{c}: no small chunk holds the whole evidence sentence")
            continue
        a = answer(client, model, extra, q["question"], chunks)
        no = gold_no(chunks, q["evidence"])
        lines.append(f"{c}: evidence chunk [{no}] of {len(chunks)}, "
                     f"{number(a['prompt_tokens'])} tokens, {a['seconds']:.1f} s, "
                     f"cited: {'yes' if cited(a['answer'], no) else 'no'}")
        lines += textwrap.wrap(a["answer"], 86, initial_indent="  ",
                               subsequent_indent="  ", max_lines=2, placeholder=" …")
    return lines


def command_select(run, client, model: str, extra: dict, line=EXAMPLE_LINE) -> list[str]:
    """One question live: which sentences does the model pick from the chunks of best
    first? The same call as in generate. Writes nothing; at most 8 lines."""
    q = run.questions[line - 1]
    chunks = run.chunks("best first", line)
    _, outline = numbered(chunks)
    every = [s for _, ss in outline for s in ss]
    kept, info = selection(client, model, extra, q["question"], chunks)
    chosen = [n for n in info["numbers"] if 1 <= n <= len(every)]
    raw = " ".join(info["raw"].split())
    if len(raw) > 40:  # the list mostly stands at the end
        raw = "… " + raw[-38:]
    before = number(sum(U.tokens_of_text(t) for t in chunks))
    after = number(sum(U.tokens_of_text(t) for t in kept))
    evidence = "yes" if gold_no(kept, q["evidence"]) is not None else "no"
    lines = [textwrap.shorten(f"Line {line}: {q['question']}", 86, placeholder=" …"),
             (f"best first: {len(chunks)} chunks, {len(every)} sentences, "
              f"{before} bge tokens"),
             (f"Model: \"{raw}\" ({number(info['prompt_tokens'])} tokens read, "
              f"{info['seconds']:.1f} s)"),
             (f"kept: {len(chosen)} of {len(every)} sentences, {after} bge tokens; "
              f"evidence in context: {evidence}")]
    show = chosen if len(chosen) <= 4 else chosen[:3]
    # "Sentence 3:" rather than "(3)", because sentences of a law often start with "(1)"
    lines += ["  " + textwrap.shorten(f"Sentence {n}: {every[n - 1]}", 84, placeholder=" …")
              for n in show]
    if len(show) < len(chosen):
        lines.append(f"  … and {len(chosen) - len(show)} more sentences")
    return lines


CONDENSE = ["best first", "budget 1,100", "budget 600", "sentences ≥ 0.45",
            "sentences ≥ 0.50", "sentences ≥ 0.55", "sentences ≥ 0.60"]


def command_condense(run) -> list[str]:
    """Without a language model: how often is the evidence sentence still in the context,
    and how many tokens remain? Fewer whole chunks against fewer sentences per chunk."""
    lines = [f"{'Context (64 questions)':24}{'evidence in context':>20}"
             f"{'bge tokens avg':>16}"]
    for c in CONDENSE:
        inside, tokens = 0, 0
        for no, q in enumerate(run.questions, 1):
            chunks = run.chunks(c, no)
            inside += gold_no(chunks, q["evidence"]) is not None
            tokens += sum(U.tokens_of_text(t) for t in chunks)
        name = "budget 2,100" if c == "best first" else c
        lines.append(f"{name:24}{inside:>20}{number(tokens / len(run.questions)):>16}")
    return lines


def after_generate(new: int, name: str) -> list[str]:
    """What comes after generate: without judgements only the costs work, everything else
    needs the judge first."""
    return [f"{new} lines new in {name}",
            "Costs work without a judge:",
            f"  ANSWERS={name} uv run python compare.py costs",
            "Everything else needs judgements first (judge see .env.example):",
            f"  ANSWERS={name} JUDGE_MODEL=<model> \\",
            "    uv run python judge.py judge"]


def main():
    a = sys.argv[1:]
    one_question = len(a) == 1 or (len(a) == 2 and a[1].isdigit())
    if a[:1] in (["show"], ["select"]) and one_question:
        line = int(a[1]) if len(a) == 2 else EXAMPLE_LINE
        if not 1 <= line <= 64:
            raise SystemExit("Line 1 to 64")
        client, model, extra = K.language_model()
        command = command_show if a[0] == "show" else command_select
        print("\n".join(command(Run(), client, model, extra, line)))
    elif a == ["condense"]:
        print("\n".join(command_condense(Run())))
    elif a == ["generate"]:
        client, model, extra = K.language_model()
        target = HERE / file_name(model)
        new = generate(Run(), client, model, extra, target)
        print("\n" + "\n".join(after_generate(new, target.name)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
