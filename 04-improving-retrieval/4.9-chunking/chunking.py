"""Four ways to split a text into chunks; sizes in tokens of bge-m3.

    uv run python chunking.py count
    uv run python chunking.py show fixed 128 working_time.md "Regulation 12"
"""
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LAWS = HERE / "laws"
HANDBOOK = HERE.parent.parent / "handbook"
SENTENCE = "SENTENCE"  # placeholder in the list of separators: split at sentence ends
SEPARATORS = ("\n\n", "\n", SENTENCE, " ")
ABBREVIATIONS = r"(?:(?:^|[\s(])(?:etc|e\.g|i\.e|S\.I|No|Nos)\.|\.\.\.)$"
SENTENCE_END = r"(?<=[.;!?:])\s+(?=[A-Z(“‘\"0-9])"


def read_laws(folder: Path = LAWS) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


@cache
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("BAAI/bge-m3")


def n_tokens(text: str) -> int:
    """Tokens as bge-m3 counts them; without the special tokens at the start and end."""
    return len(tokenizer()(text, add_special_tokens=False, verbose=False)["input_ids"])


def flat(text: str) -> str:
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    """Sentences per line. A sentence ends before a capital letter, "(", a quotation mark
    or a digit, but not after abbreviations such as "etc." or "S.I." and not after "...",
    which stands for repealed words."""
    result = []
    for line in text.splitlines():
        parts = [p for p in re.split(SENTENCE_END, line.strip()) if p]
        for i, part in enumerate(parts):
            if i > 0 and re.search(ABBREVIATIONS, result[-1]):
                result[-1] += " " + part  # "etc. Regulations 1999" stays together
            else:
                result.append(part)
    return result


# ---------- 1. Fixed size ----------
def fixed(text: str, size: int, overlap: float = 0.0) -> list[str]:
    """A window over the tokens; the text comes from the character positions of the
    tokens."""
    positions = tokenizer()(text, add_special_tokens=False, verbose=False,
                            return_offsets_mapping=True)["offset_mapping"]
    step = max(1, int(size * (1 - overlap)))  # with 20% overlap: move on by 80%
    chunks = []
    for start in range(0, len(positions), step):
        window = positions[start:start + size]
        chunks.append(text[window[0][0]:window[-1][1]])
        if start + size >= len(positions):
            break
    return chunks


# ---------- 2. Recursive ----------
def recursive(text: str, size: int, overlap: float = 0.0,
              separators=SEPARATORS) -> list[str]:
    """Split at paragraphs first, parts that are too big at lines, then at sentences,
    then at words. Afterwards join small parts until the size is reached."""

    def split(piece: str, separators) -> list[str]:
        if n_tokens(piece) <= size or not separators:
            return [piece]
        first, rest = separators[0], separators[1:]
        pieces = sentences(piece) if first == SENTENCE else piece.split(first)
        pieces = [p for p in pieces if p.strip()]
        if len(pieces) == 1:  # this separator does not occur: take the next one
            return split(piece, rest)
        result = []
        for p in pieces:
            result += split(p, rest)  # the function calls itself
        return result

    chunks, current = [], []  # current: list of (part, tokens)
    for part in split(text, list(separators)):
        n = n_tokens(part)
        if current and sum(t for _, t in current) + n > size:
            chunks.append("\n".join(p for p, _ in current))
            kept = []  # overlap: whole parts from the end of the last chunk
            for p, t in reversed(current):
                if sum(x for _, x in kept) + t > overlap * size:
                    break
                kept.insert(0, (p, t))
            current = kept
        current.append((part, n))
    chunks.append("\n".join(p for p, _ in current))
    return chunks


# ---------- 3. Semantic ----------
def semantic(text: str, embed, percentile: float = 90, buffer: int = 1) -> list[str]:
    """Cut where neighbouring sentences are least alike.
    embed(list) returns normalized vectors. Every sentence is embedded with buffer
    neighbours on the left and right, so that short sentences have enough content too."""
    s = sentences(text)
    windows = [" ".join(s[max(0, i - buffer):i + buffer + 1]) for i in range(len(s))]
    v = np.asarray(embed(windows))
    distance = 1 - np.sum(v[:-1] * v[1:], axis=1)  # 1 − cosine similarity of neighbours
    limit = np.percentile(distance, percentile)  # per text: the largest 10% at 90
    chunks, current = [], [s[0]]
    for i, d in enumerate(distance):
        if d > limit:
            chunks.append("\n".join(current))
            current = []
        current.append(s[i + 1])
    chunks.append("\n".join(current))
    return chunks


# ---------- 4. Structure ----------
def header_line(law_line: str, part: str, provision: str) -> str:
    """"# The Working Time Regulations 1998 (WTR)", "Part I · General", "Regulation 2 …"
    → "WTR › General › Regulation 2 …"."""
    short = re.search(r"\(([^)]+)\)\s*$", law_line).group(1)
    parts = (short, part.split(" · ")[-1] if part else "", provision)
    return " › ".join(p for p in parts if p)


def structure(text: str, max_tokens: int, with_header: bool = True) -> list[str]:
    """One chunk per regulation or section; long ones split at sentence ends. With a
    header line like the provenance line from 4.2; without it no heading is in the
    chunk."""
    law = re.search(r"^# .+$", text, flags=re.MULTILINE).group(0)
    chunks, part = [], ""
    for block in re.split(r"^(?=## |### )", text, flags=re.MULTILINE):
        if block.startswith("## "):
            part = block[3:].strip()
            continue
        if not block.startswith("### "):
            continue
        title, _, body = block[4:].partition("\n")
        line = header_line(law, part, title.strip())
        pieces, current = [], []
        for sentence in sentences(body):
            if current and n_tokens(" ".join([*current, sentence])) > max_tokens:
                pieces.append(" ".join(current))
                current = []
            current.append(sentence)
        pieces.append(" ".join(current))
        chunks += [f"{line}\n{p}" if with_header else p for p in pieces]
    return chunks


# ---------- Commands ----------
def number(n) -> str:
    return f"{n:,}"  # 45882 → "45,882"


def provisions(text: str) -> list[str]:
    """Every regulation or section with its heading "### Regulation n Title"."""
    blocks = re.split(r"^(?=## |### )", text, flags=re.MULTILINE)
    return [b for b in blocks if b.startswith("### ")]


def count() -> list[str]:
    """How big is the collection? Per law the provisions, tokens and the longest one."""
    head = f"{'Law':<22}{'No.':>4}{'Tokens':>7}{'longest':>8}"
    rows, everything = [], []
    for file, text in read_laws().items():
        lengths = [n_tokens(p) for p in provisions(text)]
        everything += lengths
        rows.append(f"{file.removesuffix('.md'):<22}{len(lengths):>4}"
                    f"{number(n_tokens(text)):>7}{number(max(lengths)):>8}")
    pairs = [f"{a}    {b}" for a, b in zip(rows[::2], rows[1::2])]
    total = sum(n_tokens(t) for t in read_laws().values())
    handbook = sum(n_tokens(p.read_text(encoding="utf-8")) for p in HANDBOOK.glob("*.md"))
    summary = (f"Total: {len(everything)} provisions, {number(total)} tokens; median per "
               f"provision {int(np.median(everything))}, above 512: "
               f"{sum(n > 512 for n in everything)}")
    return [f"{head}    {head}", *pairs, summary,
            f"For comparison, the handbook: {number(handbook)} tokens"]


def chunker(kind: str, size: int, embed=None):
    """Kind and size from the command line; for semantic the size is the percentile."""
    if kind == "semantic":
        return lambda text: semantic(text, embed, percentile=size)
    ways = {"fixed": fixed, "recursive": recursive, "structure": structure}
    return lambda text: ways[kind](text, size)


def short(text: str, width: int = 33) -> str:
    """Start … end of a chunk, on one line."""
    text = flat(text)
    if len(text) <= 2 * width + 3:
        return text
    return f"{text[:width].rstrip()} … {text[-width:].lstrip()}"


def show(kind: str, size: int, file: str, provision: str, embed=None) -> list[str]:
    """The chunks that touch a provision; ‖ marks start and end."""
    text = read_laws()[file]
    if kind == "semantic" and embed is None:
        from sentence_transformers import SentenceTransformer  # slow import: only here

        model = SentenceTransformer("BAAI/bge-m3")

        def embed(sentences):
            return model.encode(sentences, normalize_embeddings=True, batch_size=8)
    everything = flat(text)
    wanted = next(p for p in provisions(text) if p.startswith(f"### {provision} "))
    start = everything.index(flat(wanted))
    end = start + len(flat(wanted))
    title = flat(wanted.splitlines()[0][4:])
    hits, after = [], 0
    for chunk in chunker(kind, size, embed)(text):
        body = flat(chunk)
        if body not in everything:  # structure: the header line is not in the law
            body = flat(chunk.partition("\n")[2])
        position = everything.find(body, after)
        after = max(after, position + 1)
        if position < end and position + len(body) > start:
            hits.append(chunk)
    found = f"{len(hits)} chunk" + ("s" if len(hits) != 1 else "")
    lines = [f"{file} {title} · {kind} {size}: {found}"]
    for nr, chunk in enumerate(hits[:7], 1):
        lines.append(f"{nr:>2} {n_tokens(chunk):>4} tok ‖{short(chunk)}‖")
    return lines


def main():
    command, *rest = sys.argv[1:] or ["count"]
    if command == "show":
        kind, size, file, provision = rest
        lines = show(kind, int(size), file, provision)
    else:
        lines = count()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
