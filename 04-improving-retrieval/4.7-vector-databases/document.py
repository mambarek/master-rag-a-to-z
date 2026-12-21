"""Document model for 4.2: chunks with provenance, split in two ways."""
import re
from dataclasses import dataclass
from pathlib import Path

from load import HANDBOOK, sentences, split_sentences


@dataclass
class Chunk:
    source: str          # file, for example travel.md
    provenance: str      # chapter › section, empty for fixed length
    text: str
    sections: list[str]  # where the sentences come from, only for measuring


def outline(markdown):
    """The chapter (#) and its sections (##) with their text."""
    chapter = re.search(r"^# (.+)$", markdown, flags=re.MULTILINE).group(1).strip()
    sections = []
    for block in re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]:
        title, _, rest = block.partition("\n")
        sections.append((title.strip(), " ".join(rest.split())))
    return chapter, sections


def by_structure(markdown, source, max_chars=300):
    """Cuts at the headings; every chunk knows where it comes from."""
    chapter, sections = outline(markdown)
    return [
        Chunk(source, f"{chapter} › {title}", part, [title])
        for title, text in sections
        for part in split_sentences(text, max_chars)
    ]


def by_length(markdown, source, max_chars=300):
    """Fixed length: headings don't count, the sentences run on without a break."""
    _, sections = outline(markdown)
    everything = [(title, sentence) for title, text in sections for sentence in sentences(text)]
    groups, current = [], []
    for title, sentence in everything:
        if current and len(" ".join(s for _, s in [*current, (title, sentence)])) > max_chars:
            groups.append(current)
            current = current[-1:]  # overlap as in 2.3
        current.append((title, sentence))
    groups.append(current)
    return [
        Chunk(source, "", " ".join(s for _, s in g), list(dict.fromkeys(t for t, _ in g)))
        for g in groups
    ]


def load_chunks(split=by_structure, max_chars=300, folder=HANDBOOK):
    chunks = []
    for file in sorted(Path(folder).glob("*.md")):
        chunks += split(file.read_text(encoding="utf-8"), file.name, max_chars)
    return chunks


if __name__ == "__main__":
    for split in (by_structure, by_length):
        chunks = load_chunks(split)
        c = chunks[2]  # the same example for both ways
        print(f"{split.__name__} ({len(chunks)} chunks): {c.provenance or '(no provenance)'}")
        print(f"  sections: {c.sections}")
        print(f"  text: {c.text[:60]} …")
