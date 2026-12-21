"""Lesson 4.10: what is searched and what is delivered.

Searched are units (one text per vector), delivered are parts: a small chunk, a parent (the
provision) or sentences around a hit. Every unit says which parts it brings along. The
delivery rule is the same for all variants (deliver() further down).

Collection and tools come from lesson 4.9 (laws, tokens of bge-m3, sentence splitter).

Usage:
  uv run python units.py show parent   # a child and its parent
  uv run python units.py show window   # a sentence with its neighbours
  uv run python units.py qdrant        # parent-child with groups in Qdrant
"""
import re
import sys
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Python looks for modules in the folders of sys.path. We append the folder from 4.9 at the
# end and take laws, tokenizer and sentence splitter from there, unchanged.
sys.path.append(str(HERE.parent / "4.9-chunking"))
from chunking import (flat, header_line, n_tokens, number, read_laws,  # noqa: E402
                      recursive, sentences)

EXAMPLE_LINE = 37  # line in the test set of 4.9, counted from 1: start of maternity leave


@dataclass(frozen=True)
class Part:
    """Something that can be delivered. header: the provenance line, empty if none;
    context: the context sentence of the model, empty if none."""
    header: str
    text: str
    context: str = ""


@dataclass(frozen=True)
class Unit:
    """A search unit: text is embedded, positions point to parts of the same file."""
    source: str
    text: str
    positions: tuple[int, ...]


@dataclass
class Variant:
    name: str
    units: list[Unit]
    parts: dict[str, list[Part]]  # per file the parts in the order of the law


def is_heading(sentence: str) -> bool:
    return sentence.lstrip().startswith("#")


# ---------- Parts ----------
def provision_sentences(text: str) -> list[tuple[str, list[str]]]:
    """Per provision (### …) the header line and the sentences of its body."""
    law = re.search(r"^# .+$", text, flags=re.MULTILINE).group(0)
    result, part = [], ""
    for block in re.split(r"^(?=## |### )", text, flags=re.MULTILINE):
        if block.startswith("## "):
            part = block[3:].strip()
            continue
        if not block.startswith("### "):
            continue
        title, _, body = block[4:].partition("\n")
        result.append((header_line(law, part, title.strip()), sentences(body)))
    return result


def provision_parts(text: str, max_tokens: int) -> list[Part]:
    """Like structure() in 4.9, but header line and body kept apart: one part per
    provision, long provisions split at sentence ends."""
    parts = []
    for header, body in provision_sentences(text):
        current = []
        for sentence in body:
            if current and n_tokens(" ".join([*current, sentence])) > max_tokens:
                parts.append(Part(header, " ".join(current)))
                current = []
            current.append(sentence)
        parts.append(Part(header, " ".join(current)))
    return parts


def headers(sentences_of_file: list[str]) -> list[str]:
    """Per sentence the header line of its provision; empty for headings and all before."""
    law, part, title, result = "", "", "", []
    for s in sentences_of_file:
        line = s.strip()
        if line.startswith("### "):
            title = line[4:].strip()
        elif line.startswith("## "):
            part, title = line[3:].strip(), ""
        elif line.startswith("# "):
            law, title = line, ""
        in_body = law and title and not is_heading(s)
        result.append(header_line(law, part, title) if in_body else "")
    return result


def with_header(header: str, text: str) -> str:
    return f"{header}\n{text}" if header else text


# ---------- Variants ----------
def small_chunks(texts: dict, size=128, name="recursive 128") -> Variant:
    """As in 4.9: split recursively; every chunk is search unit and part at once."""
    units, parts = [], {}
    for source, text in texts.items():
        parts[source] = [Part("", s) for s in recursive(text, size)]
        units += [Unit(source, p.text, (i,)) for i, p in enumerate(parts[source])]
    return Variant(name, units, parts)


def structure(texts: dict, max_tokens=512, header=True, name="structure 512") -> Variant:
    """As in 4.9: the provision is searched and delivered."""
    units, parts = [], {}
    for source, text in texts.items():
        parts[source] = [p if header else Part("", p.text)
                         for p in provision_parts(text, max_tokens)]
        units += [Unit(source, with_header(p.header, p.text), (i,))
                  for i, p in enumerate(parts[source])]
    return Variant(name, units, parts)


def parent_child(texts: dict, max_tokens=512, children="recursive", child_header=True,
                 name="parent-child") -> Variant:
    """Search small, deliver big. Parents: the provisions as in structure 512. Children:
    small chunks from the body (recursive 128) or its sentences, with the header line in
    front if wanted. Every child brings its parent along."""
    units, parts = [], {}
    for source, text in texts.items():
        parts[source] = provision_parts(text, max_tokens)
        for no, parent in enumerate(parts[source]):
            if children == "recursive":
                pieces = recursive(parent.text, 128)
            else:
                pieces = sentences(parent.text)
            header = parent.header if child_header else ""
            units += [Unit(source, with_header(header, c), (no,)) for c in pieces]
    return Variant(name, units, parts)


def sentence_window(texts: dict, w=2, header=True, name="window ±2 +header") -> Variant:
    """Search a sentence, deliver its neighbours. Parts: all sentences of the file
    (headings too). Searched are only the sentences of the body, with the header line in
    front if wanted; each brings w sentences before and after (fewer at the edge of the
    file)."""
    units, parts = [], {}
    for source, text in texts.items():
        ss = sentences(text)
        parts[source] = [Part("", s) for s in ss]  # delivered are the sentences, no header
        for i, (s, h) in enumerate(zip(ss, headers(ss))):
            if is_heading(s):
                continue
            window = tuple(range(max(0, i - w), min(len(ss), i + w + 1)))
            units.append(Unit(source, with_header(h if header else "", s), window))
    return Variant(name, units, parts)


def with_context(texts: dict, contexts: dict, header=True, when_delivering=True,
                 name="S512 +hdr +ctx") -> Variant:
    """Structure 512 with the context sentence of the model in front of the body.
    contexts: (file, number of the chunk) → context sentence. when_delivering=False: only
    for the search, delivered is the chunk without it."""
    units, parts = [], {}
    for source, text in texts.items():
        parts[source] = []
        for no, p in enumerate(provision_parts(text, 512)):
            context = contexts[source, no]
            h = p.header if header else ""
            units.append(Unit(source, with_header(h, f"{context}\n{p.text}"), (no,)))
            parts[source].append(Part(h, p.text, context if when_delivering else ""))
    return Variant(name, units, parts)


# ---------- The delivery rule ----------
@cache
def tokens_of_text(text: str) -> int:
    return n_tokens(text)  # remembered: the same texts come back with every question


def tokens(part: Part) -> int:
    """Tokens of a part as it is delivered: with header line and context sentence."""
    return tokens_of_text("\n".join(x for x in (part.header, part.context, part.text) if x))


def runs(positions) -> list[list[int]]:
    """[5, 1, 2, 3, 7] → [[1, 2, 3], [5], [7]]: what follows on directly."""
    result = []
    for p in sorted(positions):
        if result and p == result[-1][-1] + 1:
            result[-1].append(p)
        else:
            result.append([p])
    return result


def text_of(variant: Variant, source: str, positions) -> str:
    """The parts in the order of the law. The header line stands before the first part
    and whenever it changes; two parts of the same provision get it once. Context
    sentences stand below the header line, so the text stays in one piece."""
    blocks = []  # one block per header line: header line, context sentences, texts
    for p in sorted(positions):
        part = variant.parts[source][p]
        if not blocks or (part.header and part.header != blocks[-1]["header"]):
            blocks.append({"header": part.header, "contexts": [], "texts": []})
        if part.context:
            blocks[-1]["contexts"].append(part.context)
        blocks[-1]["texts"].append(part.text)
    lines = []
    for b in blocks:
        lines += [x for x in (b["header"], *b["contexts"]) if x] + [" ".join(b["texts"])]
    return "\n".join(lines)


def steps(variant: Variant, ranking, merge=True) -> list[tuple]:
    """Along the ranking: per hit (file, positions, tokens).

    Merged, a hit brings only what is not delivered yet, and costs only that; if it
    brings nothing new, it drops out. Separate, only a hit drops out that brings exactly
    the same positions as an earlier one (the same parent)."""
    result = []
    delivered = set()  # merged: (file, position)
    seen = set()       # separate: (file, positions)
    for i in ranking:
        u = variant.units[i]
        if merge:
            new = tuple(p for p in u.positions if (u.source, p) not in delivered)
            if not new:
                continue
            delivered.update((u.source, p) for p in new)
            cost = sum(tokens(variant.parts[u.source][p]) for p in new)
            result.append((u.source, new, cost))
        elif (u.source, u.positions) not in seen:
            seen.add((u.source, u.positions))
            cost = tokens_of_text(text_of(variant, u.source, u.positions))
            result.append((u.source, u.positions, cost))
    return result


def within_budget(steps_: list[tuple], budget: int) -> int:
    """How many steps fit: in order, until the next one no longer fits; at least one,
    even if it alone is too big already."""
    count, total = 0, 0
    for _, _, cost in steps_:
        if count and total + cost > budget:
            break
        count, total = count + 1, total + cost
    return count


def deliver(variant: Variant, ranking, budget: int, merge=True) -> list[tuple]:
    """What goes into the prompt: (file, text) in the order of the hits.

    Merged, everything delivered from one file that follows on directly becomes one
    text; it stands at the place of its best hit, inside in the order of the law."""
    every = steps(variant, ranking, merge)
    taken = every[:within_budget(every, budget)]
    if not merge:
        return [(source, text_of(variant, source, pos)) for source, pos, _ in taken]
    brought_by = {}  # (file, position) → number of the step that brought it
    for no, (source, pos, _) in enumerate(taken):
        for p in pos:
            brought_by[source, p] = no
    texts = []
    for source in dict.fromkeys(s for s, _, _ in taken):
        for run in runs(p for (file, p) in brought_by if file == source):
            first = min(brought_by[source, p] for p in run)
            texts.append((first, source, text_of(variant, source, run)))
    return [(source, text) for _, source, text in sorted(texts)]


# ---------- Parent-child in Qdrant ----------
def parent_numbers(variant: Variant) -> dict[tuple[str, int], int]:
    """(file, position) → one number across all files: the id of the parent."""
    every = [(s, p) for s, parts in variant.parts.items() for p in range(len(parts))]
    return {place: no for no, place in enumerate(every)}


def qdrant_parents(client, variant: Variant, vectors, children="law_children",
                   parents="law_parents") -> None:
    """Two collections: the children with a vector and the number of their parent, the
    parents only with text (no vector; they are never searched, only looked up)."""
    from qdrant_client import models

    numbers = parent_numbers(variant)
    for name in (children, parents):
        if client.collection_exists(name):
            client.delete_collection(name)
    client.create_collection(children, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    client.create_payload_index(children, field_name="parent",
                                field_schema=models.PayloadSchemaType.INTEGER)
    client.create_collection(parents, vectors_config={})  # payload only
    points = [models.PointStruct(id=i, vector=[float(x) for x in v],
                                 payload={"parent": numbers[u.source, u.positions[0]],
                                          "source": u.source, "text": u.text})
              for i, (u, v) in enumerate(zip(variant.units, vectors))]
    for start in range(0, len(points), 256):
        client.upsert(children, points=points[start:start + 256], wait=True)
    client.upsert(parents, wait=True, points=[
        models.PointStruct(id=no, vector={},
                           payload={"source": s, "text": text_of(variant, s, [p])})
        for (s, p), no in numbers.items()])


def groups(client, question_vector, count: int, children="law_children",
           parents="law_parents") -> list[tuple[int, str, str]]:
    """The hits grouped by parent: per parent the best child (group_size=1), in the order
    of the best children; with_lookup fetches the parent from the second collection.
    → (number of the parent, best child, parent)"""
    from qdrant_client import models

    answer = client.query_points_groups(
        children, group_by="parent", query=[float(x) for x in question_vector],
        limit=count, group_size=1, search_params=models.SearchParams(exact=True),
        with_lookup=models.WithLookup(collection=parents, with_payload=True,
                                      with_vectors=False))
    return [(g.id, g.hits[0].payload["text"], g.lookup.payload["text"])
            for g in answer.groups]


# ---------- Commands ----------
def short(header: str) -> str:
    """"MPL › Maternity leave › Regulation 4 Entitlement …" → "MPL reg. 4"; sections of
    an act become "ERA s. 98"."""
    pieces = header.split(" › ")
    found = re.match(r"(Regulation|Section) (\S+)", pieces[-1])
    if not found:
        return f"{pieces[0]} {pieces[-1]}"
    word = "reg." if found.group(1) == "Regulation" else "s."
    return f"{pieces[0]} {word} {found.group(2)}"


def shorten(text: str, width=86) -> str:
    """At most width characters; what does not fit ends at a word boundary with "…"."""
    if len(text) <= width:
        return text
    return text[:width - 2].rsplit(" ", 1)[0] + " …"


def start_end(text: str, width: int) -> str:
    """"Start … end" in at most width characters."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    half = (width - 3) // 2
    start = text[:half].rsplit(" ", 1)[0]  # whole words only
    end = text[-half:].split(" ", 1)[-1]
    return f"{start} … {end}"


def example(texts: dict) -> dict:
    """The question from line 37 of the test set (4.9)."""
    from measure import read_test_set

    return read_test_set(texts)[EXAMPLE_LINE - 1]


def command_show(texts: dict, what: str) -> list[str]:
    """A child and its parent, or a sentence with its window: on the example."""
    q = example(texts)
    source, evidence = q["source"], flat(q["evidence"])
    if what == "parent":
        v = parent_child(texts)
        child = next(u for u in v.units
                     if u.source == source and evidence in flat(u.text))
        no = child.positions[0]
        parent = v.parts[source][no]
        siblings = [u for u in v.units if u.source == source and u.positions == (no,)]
        return [f"{len(parent_numbers(v))} parents (structure 512), "
                f"{number(len(v.units))} children (up to 128 tokens, header line in front)",
                shorten(f"Header line: {parent.header}"),
                f"Child {siblings.index(child) + 1} of {len(siblings)}, "
                f"with header line {tokens_of_text(child.text)} tokens:",
                "  " + start_end(child.text.split("\n", 1)[1], 84),
                f"Its parent (number {parent_numbers(v)[source, no]}), "
                f"with header line {tokens(parent)} tokens:",
                "  " + start_end(parent.text, 84),
                "The child is searched, the parent is delivered."]
    if what == "window":
        v = sentence_window(texts)
        ss = [p.text for p in v.parts[source]]
        middle = next(i for i, s in enumerate(ss) if evidence in flat(s))
        every = sum(map(len, v.parts.values()))
        searched = len(v.units)
        skipped = every - searched
        lines = [f"{number(every)} sentences and headings; searched are the "
                 f"{number(searched)} sentences, not the {number(skipped)} headings",
                 f"Window ±2 around the evidence sentence from line {EXAMPLE_LINE} "
                 f"({short(headers(ss)[middle])}):"]
        for i in range(middle - 2, middle + 3):
            distance = "→  0" if i == middle else f"  {i - middle:+d}"
            lines.append(shorten(f"{distance}  {ss[i]}"))
        lines.append("The sentence is searched with its header line, the window is "
                     "delivered.")
        return lines
    raise KeyError(what)


def command_qdrant(texts: dict) -> list[str]:
    from measure import MODEL, connect
    from sentence_transformers import SentenceTransformer  # the import takes a while

    model = SentenceTransformer(MODEL)
    v = parent_child(texts)
    vectors = model.encode([u.text for u in v.units], normalize_embeddings=True,
                           batch_size=8)
    client = connect()
    qdrant_parents(client, v, vectors)
    q = example(texts)
    question = model.encode([q["question"]], normalize_embeddings=True)[0]
    start = time.time()
    every = groups(client, question, len(parent_numbers(v)))  # the whole ranking
    ms = (time.time() - start) * 1000
    lines = [f"law_children: {number(len(v.units))} children with a vector and the "
             "number of their parent",
             f"law_parents: {len(every)} parents, text only, no vector",
             shorten(f"Question (line {EXAMPLE_LINE}): {q['question']}")]
    for rank, (_, child, _) in enumerate(every[:3], start=1):
        header, body = child.split("\n", 1)
        body = " ".join(body.split())  # small parts are joined by line breaks
        lines.append(shorten(f"{rank}  {short(header):<14} best child: {body}"))
    lines.append(f"{len(every)} groups in {ms:.0f} ms, every parent once.")
    return lines


def main():
    command = sys.argv[1:]
    texts = read_laws()
    if command in (["show", "parent"], ["show", "window"]):
        print("\n".join(command_show(texts, command[1])))
    elif command == ["qdrant"]:
        print("\n".join(command_qdrant(texts)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
