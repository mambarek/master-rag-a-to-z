"""New in 8.3: a knowledge graph from the handbook, local and global search as in GraphRAG.

  uv run python knowledge_graph.py extract            # the long step: one call per section
  uv run python knowledge_graph.py show
  uv run python knowledge_graph.py reports            # community reports, one call each
  uv run python knowledge_graph.py neighbors "F-17"
  uv run python knowledge_graph.py ask "What do I need a receipt for?" --route local
"""
import argparse
import collections
import json
import os
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import openai
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from document import load_chunks
from load import sentences

FOLDER = Path(__file__).parent
EXTRACTION_FILE = FOLDER / "knowledge_graph.jsonl"
REPORTS_FILE = FOLDER / "reports.json"

# In prompts every character counts. A \ at the end of a line continues the line in the
# code, without a line break in the text.
EXTRACTION = """You build a knowledge graph from the handbook of Northwind Ltd. \
From the section, name the important things (entities): rules, forms, deadlines, \
amounts, roles and people, places, tools, processes such as a business trip or a \
leave request. Write each name briefly and as it appears in the text, in the singular. A \
form is named by its number, for example F-17. For each entity choose the matching kind \
from the list. Then name the relations between these entities, each with a short \
sentence from the text. Do not invent anything that is not in the section."""
REPORT = """You summarize part of a knowledge graph from the handbook of Northwind Ltd. \
title: a short title for this group. summary: what the entities and relations say, with \
all rules, deadlines, amounts and forms, in at most five sentences."""
PART = """You get a report on part of the handbook of Northwind Ltd and a question. \
answer: what the report contributes to the question, as a short list, empty if nothing. \
score: how helpful the report is for the question, from 0 to 100."""
ANSWER = """You answer questions about the handbook of Northwind Ltd only from the given \
text. Name everything from the text that fits the question, as a short list. If the \
text says nothing about it, say so."""

KINDS = Literal[
    "Role",
    "Form",
    "Deadline",
    "Amount",
    "Place",
    "Tool",
    "Process",
    "Rule",
    "Person",
    "Item",
]
LIMIT = {"extraction": 2000}  # at most this many tokens of answer, per purpose
LIMIT_OTHERWISE = 1000
TIMEOUT = 180  # seconds per call
NO_REPORT = "The reports say nothing about this."
ROUTES = ("vector5", "vector10", "vector_same", "local", "vector5_local", "global",
          "everything", "oracle")
THRESHOLD = 0.85  # from here on two names belong together (cosine)


class Entity(BaseModel):
    name: str
    kind: KINDS
    description: str


class Relation(BaseModel):
    source: str
    target: str
    description: str


class GraphPiece(BaseModel):
    entities: list[Entity]
    relations: list[Relation]


class Report(BaseModel):
    title: str
    summary: str


class Part(BaseModel):
    score: int
    answer: str


class Answer(BaseModel):
    answer: str


def corpus():
    """The sections the role everyone may see, without quarantine (5.2, 5.3).
    ID "file#Heading" as in the test sets; the chunks of a section joined.
    Chunks overlap by one sentence (2.3): the repeated sentence goes in only once."""
    texts = {}
    for c in load_chunks():
        if c.access != "everyone":
            continue
        section_id = f"{c.source}#{c.sections[0]}"
        if section_id not in texts:
            texts[section_id] = c.text
            continue
        first, *rest = sentences(c.text)
        if texts[section_id].endswith(first):
            texts[section_id] = " ".join([texts[section_id], *rest])
        else:  # the chunk before it is in quarantine
            texts[section_id] = f"{texts[section_id]} {c.text}"
    return texts


@dataclass
class Costs:
    """Counters per purpose: calls, failures (with the reason), tokens ("… in", "… out")."""
    calls: collections.Counter = field(default_factory=collections.Counter)
    failures: collections.Counter = field(default_factory=collections.Counter)
    tokens: collections.Counter = field(default_factory=collections.Counter)


def connect():
    """max_retries=0: the time limit really holds, and every call is counted."""
    load_dotenv()
    return openai.OpenAI(base_url=os.environ["LLM_BASE_URL"],
                         api_key=os.environ["LLM_API_KEY"], max_retries=0)


def ask_for(client, system, message, cls, purpose, costs):
    """Like ask_for from 7.4, plus limits for length and time, and counters. A failure and
    invalid JSON give None and are counted per purpose; errors in the code stop the run."""
    costs.calls[purpose] += 1
    schema = {"name": cls.__name__.lower(), "schema": cls.model_json_schema()}
    try:
        response = client.chat.completions.create(
            model=os.environ["LLM_MODEL"],
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": message}],
            temperature=0,
            max_tokens=LIMIT.get(purpose, LIMIT_OTHERWISE),
            timeout=TIMEOUT,
            response_format={"type": "json_schema", "json_schema": schema},
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        )
    except openai.APIError as error:  # time limit, connection, error of the server
        costs.failures[f"{purpose} {type(error).__name__}"] += 1
        return None
    costs.tokens[f"{purpose} in"] += response.usage.prompt_tokens
    costs.tokens[f"{purpose} out"] += response.usage.completion_tokens
    choice = response.choices[0]
    if choice.finish_reason == "length":
        costs.failures[f"{purpose} length"] += 1
        return None
    try:
        return cls.model_validate_json(choice.message.content)
    except ValidationError:
        costs.failures[f"{purpose} invalid"] += 1
        return None


def extract(client, texts, costs, target):
    """One call per section; every line is written at once (flush)."""
    result = {}
    with open(target, "w", encoding="utf-8") as out:
        for section_id, text in texts.items():
            start = time.time()
            piece = ask_for(client, EXTRACTION, f"Section {section_id}:\n{text}",
                            GraphPiece, "extraction", costs)
            result[section_id] = piece.model_dump() if piece else None
            line = {"id": section_id, "seconds": round(time.time() - start, 2),
                    "piece": result[section_id]}
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            out.flush()
            n = len(piece.entities) if piece else "invalid"
            print(f"{section_id:48} {line['seconds']:5.1f} s  {n} entities", flush=True)
    return result


def load_extraction(path=EXTRACTION_FILE):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line["id"]: line["piece"] for line in map(json.loads, lines)}


def normal(name):
    """One spelling: NFKC (e.g. "ﬁ" becomes "fi"), lower case, no commas, whitespace."""
    name = unicodedata.normalize("NFKC", name).casefold().replace(",", "")
    return " ".join(name.split())


def merge(names, vectors, threshold=THRESHOLD):
    """Name -> winner. A helper graph gets an edge for each pair with cosine >= threshold;
    every connected part becomes one node, the shortest name wins."""
    helper = nx.Graph()
    helper.add_nodes_from(names)
    if names:
        similar = vectors @ vectors.T  # the vectors are normalized: dot product = cosine
        for i, j in zip(*np.nonzero(np.triu(similar >= threshold, k=1))):
            helper.add_edge(names[i], names[j])
    to = {}
    for part in nx.connected_components(helper):
        winner = min(part, key=lambda n: (len(n), n))
        to.update({n: winner for n in part})
    return to


def merged(to):
    """The groups with more than one name, sorted (for the output)."""
    groups = collections.defaultdict(list)
    for name, winner in to.items():
        groups[winner].append(name)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def build_knowledge_graph(extraction, model, threshold=THRESHOLD):
    """Nodes with kind, descriptions and sections (provenance), edges with descriptions.
    Also returns what was dropped."""
    dropped = collections.Counter()
    valid = {k: g for k, g in extraction.items() if g is not None}
    dropped["invalid"] = len(extraction) - len(valid)
    names = sorted({normal(e["name"]) for g in valid.values() for e in g["entities"]}
                   - {""})
    vectors = model.encode(names, normalize_embeddings=True) if names else None
    to = merge(names, vectors, threshold)
    knowledge_graph = nx.Graph()
    kinds = collections.defaultdict(list)
    for section_id, g in valid.items():
        for e in g["entities"]:
            n = to.get(normal(e["name"]))
            if n is None:
                dropped["empty name"] += 1
                continue
            if n not in knowledge_graph:
                knowledge_graph.add_node(n, descriptions=[], sections=set())
            knowledge_graph.nodes[n]["descriptions"].append(e["description"])
            knowledge_graph.nodes[n]["sections"].add(section_id)
            kinds[n].append(e["kind"])
    for n, found in kinds.items():  # the most frequent kind; on a tie the one seen first
        knowledge_graph.nodes[n]["kind"] = collections.Counter(found).most_common(1)[0][0]
    for g in valid.values():
        for r in g["relations"]:
            a, b = to.get(normal(r["source"])), to.get(normal(r["target"]))
            if a not in knowledge_graph or b not in knowledge_graph:
                dropped["unknown end"] += 1
            elif a == b:
                dropped["loop"] += 1
            else:
                if not knowledge_graph.has_edge(a, b):
                    knowledge_graph.add_edge(a, b, descriptions=[])
                knowledge_graph.edges[a, b]["descriptions"].append(r["description"])
    return knowledge_graph, +dropped  # + leaves out counters at 0


class VectorSearch:
    """The same level as the graph: whole sections, bge-m3, cosine with numpy.
    Simpler than the assistant's search (without Qdrant, BM25 and reranker)."""

    def __init__(self, model, texts):
        self.model = model
        self.ids = list(texts)
        inputs = [f"{k.split('#', 1)[1]}\n{t}" for k, t in texts.items()]  # title, text
        self.vectors = model.encode(inputs, normalize_embeddings=True)

    def search(self, question, k):
        v = self.model.encode(question, normalize_embeddings=True)
        best = np.argsort(-(self.vectors @ v), kind="stable")[:k]
        return [self.ids[i] for i in best]


class EntitySearch:
    """Local search, modeled on GraphRAG local: find the entities that fit the question,
    then fetch their sections and their relations in the graph."""

    def __init__(self, model, knowledge_graph, ids):
        self.model = model
        self.knowledge_graph = knowledge_graph
        self.rank = {k: i for i, k in enumerate(ids)}  # order in the corpus
        self.names = sorted(knowledge_graph.nodes)
        data = knowledge_graph.nodes
        inputs = [f"{n}: {' '.join(data[n]['descriptions'][:2])}" for n in self.names]
        self.vectors = model.encode(inputs, normalize_embeddings=True)

    def entities(self, question, n=2):
        v = self.model.encode(question, normalize_embeddings=True)
        return [self.names[i] for i in np.argsort(-(self.vectors @ v), kind="stable")[:n]]

    def local(self, question, n=2):
        """Sections of the n best entities (by rank, then as in the corpus) and the
        relations of their direct edges as lines, at most ten."""
        best = self.entities(question, n)
        sections = []
        for name in best:
            own = self.knowledge_graph.nodes[name]["sections"]
            for k in sorted(own, key=self.rank.get):
                if k not in sections:
                    sections.append(k)
        lines = set()
        for name in best:
            for a, b, data in self.knowledge_graph.edges(name, data=True):
                a, b = sorted((a, b))  # undirected: each edge only once
                lines.add(f"{a} – {b}: {' '.join(data['descriptions'][:2])}")
        return sections, sorted(lines)[:10]


def context(ids, texts, edges=()):
    """ID and text per section, a blank line in between; the relations as their own part."""
    parts = [f"{k}\n{texts[k]}" for k in ids]
    if edges:
        parts.append("Relations:\n" + "\n".join(f"- {line}" for line in edges))
    return "\n\n".join(parts)


def answer(client, context_text, question, costs, purpose="answer"):
    """The same answer prompt for every route; only the context differs."""
    a = ask_for(client, ANSWER, f"Text:\n{context_text}\n\nQuestion: {question}", Answer,
                purpose, costs)
    return a.answer if a else ""


def communities(knowledge_graph):
    """Louvain with a fixed seed (the same result in every run); only communities with more
    than one node, the largest first."""
    parts = nx.community.louvain_communities(knowledge_graph, seed=42)
    return sorted((c for c in parts if len(c) > 1), key=lambda c: (-len(c), min(c)))


def community_text(knowledge_graph, nodes):
    """Input for a community report: the nodes with their kind, then the edges inside."""
    data = knowledge_graph.nodes
    lines = [f"- {n} ({data[n]['kind']}): {' '.join(data[n]['descriptions'][:2])}"
             for n in sorted(nodes)]
    sub = knowledge_graph.subgraph(nodes)
    for a, b in sorted(tuple(sorted(e)) for e in sub.edges):
        lines.append(f"- {a} – {b}: {' '.join(sub.edges[a, b]['descriptions'][:2])}")
    return "\n".join(lines)


def write_reports(client, knowledge_graph, groups, costs):
    """One community report per community; None if the call fails."""
    return [ask_for(client, REPORT, community_text(knowledge_graph, c), Report,
                    "report", costs) for c in groups]


def best_parts(parts, n=10):
    """Choose the map results: scores clamped to 0 to 100, only scores > 0 with an answer,
    the n best; on a tie the earlier report."""
    good = []
    for i, p in enumerate(parts):
        if p is None:
            continue
        score = min(max(p.score, 0), 100)
        if score > 0 and p.answer.strip():
            good.append((i, Part(score=score, answer=p.answer)))
    return sorted(good, key=lambda x: (-x[1].score, x[0]))[:n]


def global_search(client, reports, question, costs):
    """Map-reduce as in GraphRAG global: every report contributes to the question (map), the
    best partial answers become one answer (reduce). Also returns the number of parts."""
    parts = []
    for r in reports:
        if r is None:  # the report failed: nothing to ask
            parts.append(None)
            continue
        message = f"Report: {r.title}\n{r.summary}\n\nQuestion: {question}"
        parts.append(ask_for(client, PART, message, Part, "map", costs))
    best = best_parts(parts)
    if not best:  # no call without content
        costs.failures["global without parts"] += 1
        return NO_REPORT, 0
    text = "\n\n".join(f"Partial answer ({p.score} points):\n{p.answer}" for _, p in best)
    return answer(client, text, question, costs, purpose="reduce"), len(best)


class Routes:
    """Routes to the answer, all with the same answer prompt; only the context changes."""

    def __init__(self, texts, model, knowledge_graph, reports=()):
        self.texts = texts
        self.vector = VectorSearch(model, texts)
        self.entities = EntitySearch(model, knowledge_graph, list(texts))
        self.reports = list(reports)

    def sections(self, route, question, sources=()):
        """IDs and edge lines that a route puts into the context (except global)."""
        if route == "vector5":
            return self.vector.search(question, 5), []
        if route == "vector10":
            return self.vector.search(question, 10), []
        if route == "everything":
            return list(self.texts), []
        if route == "oracle":  # perfect search: exactly the sources, order as in the corpus
            return [k for k in self.texts if k in sources], []
        local, edges = self.entities.local(question)
        if route == "local":
            return local, edges
        if route == "vector_same":  # as many sections as local: a fair comparison
            return self.vector.search(question, len(local)), []
        if route == "vector5_local":
            v5 = self.vector.search(question, 5)
            return v5 + [k for k in local if k not in v5], edges
        raise ValueError(f"no route with sections: {route}")

    def respond(self, client, route, question, costs, sources=()):
        if route == "global":
            text, parts = global_search(client, self.reports, question, costs)
            return {"answer": text, "sections": [], "edges": [], "parts": parts}
        ids, edges = self.sections(route, question, sources)
        text = answer(client, context(ids, self.texts, edges), question, costs)
        return {"answer": text, "sections": ids, "edges": edges, "parts": None}


def save_reports(path, groups, reports):
    data = [{"nodes": sorted(c), "report": r.model_dump() if r else None}
            for c, r in zip(groups, reports)]
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_reports(path=REPORTS_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Report(**d["report"]) if d["report"] else None for d in data]


def load_model():
    from sentence_transformers import SentenceTransformer  # only here: loading takes time

    return SentenceTransformer("BAAI/bge-m3")


def show(extraction, model):
    """What is in the graph: merging at two thresholds, kinds, communities."""
    texts = corpus()
    invalid = sum(g is None for g in extraction.values())
    print(f"{len(extraction)} sections, invalid: {invalid}")
    names = sorted({normal(e["name"]) for g in extraction.values() if g
                    for e in g["entities"]} - {""})
    vectors = model.encode(names, normalize_embeddings=True)
    for threshold in (THRESHOLD, 0.80):
        groups = merged(merge(names, vectors, threshold))
        print(f"\nMerged from {threshold:.2f} ({len(groups)} groups):")
        for group in groups:
            print("  " + " | ".join(group))
    knowledge_graph, dropped = build_knowledge_graph(extraction, model)
    g = knowledge_graph
    print(f"\n{g.number_of_nodes()} nodes, {g.number_of_edges()} edges,"
          f" dropped: {dict(dropped)}")
    kinds = collections.Counter(d["kind"] for _, d in knowledge_graph.nodes(data=True))
    print("Kinds:", ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    parts = nx.community.louvain_communities(knowledge_graph, seed=42)
    groups = communities(knowledge_graph)
    quality = nx.community.modularity(knowledge_graph, parts)
    print(f"\n{len(groups)} communities with more than one node,"
          f" modularity {quality:.3f}")
    for number, c in enumerate(groups):
        more = " …" if len(c) > 6 else ""
        print(f"  {number:2}: {len(c):2} nodes: {', '.join(sorted(c)[:6])}{more}")
    inside = {k for c in groups for n in c for k in knowledge_graph.nodes[n]["sections"]}
    print("Sections without a community:", ", ".join(sorted(set(texts) - inside)) or "none")


def neighbors(knowledge_graph, model, name):
    n = normal(name)
    if n not in knowledge_graph:
        similar = EntitySearch(model, knowledge_graph, []).entities(name, 5)
        print(f'No node "{n}". Similar: {", ".join(similar)}')
        return
    data = knowledge_graph.nodes[n]
    print(f"{n} ({data['kind']}), from {', '.join(sorted(data['sections']))}")
    for d in data["descriptions"]:
        print(f"  · {d}")
    for neighbor in sorted(knowledge_graph.neighbors(n)):
        edge = knowledge_graph.edges[n, neighbor]
        print(f"  – {neighbor}: {'; '.join(edge['descriptions'])}")


def show_piece(piece):
    """A graph piece in readable form, as the model wrote it."""
    if piece is None:
        print("(no valid graph piece)")
        return
    for e in piece.entities:
        print(f"{e.name} ({e.kind}): {e.description}")
    print("Relations:")
    for r in piece.relations:
        print(f"  {r.source} – {r.target}: {r.description}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("extract")
    p.add_argument("--only", metavar="ID", help="only one section, save nothing")
    commands.add_parser("show")
    commands.add_parser("reports")
    p = commands.add_parser("neighbors")
    p.add_argument("name")
    p = commands.add_parser("ask")
    p.add_argument("text")
    p.add_argument("--route", choices=[r for r in ROUTES if r != "oracle"], default="local")
    a = parser.parse_args()
    costs = Costs()
    if a.command == "extract":
        texts = corpus()
        if a.only is None:
            extract(connect(), texts, costs, EXTRACTION_FILE)
        elif a.only not in texts:
            raise SystemExit(f"Unknown section: {a.only}")
        else:  # the same call as in extract, only without a file
            message = f"Section {a.only}:\n{texts[a.only]}"
            show_piece(ask_for(connect(), EXTRACTION, message, GraphPiece,
                               "extraction", costs))
        print(f"Calls {dict(costs.calls)}, failures {dict(costs.failures)},"
              f" tokens {dict(costs.tokens)}")
        return
    model = load_model()
    if a.command == "show":
        show(load_extraction(), model)
        return
    knowledge_graph, _ = build_knowledge_graph(load_extraction(), model)
    if a.command == "neighbors":
        neighbors(knowledge_graph, model, a.name)
    elif a.command == "reports":
        groups = communities(knowledge_graph)
        reports = write_reports(connect(), knowledge_graph, groups, costs)
        save_reports(REPORTS_FILE, groups, reports)
        for number, r in enumerate(reports):
            text = f"{r.title}: {r.summary}" if r else "(failed)"
            print(f"{number:2} {text}")
    else:
        reports = load_reports() if a.route == "global" else []
        routes = Routes(corpus(), model, knowledge_graph, reports)
        if a.route in ("local", "vector5_local"):
            print("Entities:", ", ".join(routes.entities.entities(a.text)))
        result = routes.respond(connect(), a.route, a.text, costs)
        print("Sections:", ", ".join(result["sections"]) or "-")
        for line in result["edges"]:
            print("  Relation:", line)
        print(f"\n{result['answer']}\n\nCalls: {sum(costs.calls.values())}")
    if costs.failures:
        print("Failures:", dict(costs.failures))


if __name__ == "__main__":
    main()
