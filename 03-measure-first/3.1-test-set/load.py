"""Load the handbook and split it into sections (as in 2.4, plus a fixed ID per section)."""
import re
from dataclasses import dataclass
from pathlib import Path

HANDBOOK = Path(__file__).parents[2] / "handbook"


@dataclass
class Section:
    source: str
    title: str
    text: str

    @property
    def id(self):
        return f"{self.source}#{self.title}"


NO_END = r"\b(e\.g|i\.e|approx|vs|No|Dr|Mr|Mrs|Ms)\.$"


def sentences(text):
    """Splits at sentence ends, but not after common abbreviations."""
    result = []
    for part in re.split(r"(?<=[.!?])\s+", text):
        before = result[-1] if result else ""
        if re.search(NO_END, before):
            result[-1] = f"{before} {part}"
        else:
            result.append(part)
    return result


def split_sentences(text, max_chars):
    """Packs sentences into chunks; the last sentence also starts the next chunk."""
    chunks, current = [], []
    for sentence in sentences(text):
        if current and len(" ".join([*current, sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-1:]  # overlap
            if len(" ".join([*current, sentence])) > max_chars:
                current = []
        current.append(sentence)
    return [*chunks, " ".join(current)]


def split_markdown(markdown, source, max_chars=300):
    """One section per heading; long sections are split further."""
    result = []
    for block in re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]:
        title, _, rest = block.partition("\n")
        text = " ".join(rest.split())
        if text:
            for chunk in split_sentences(text, max_chars):
                result.append(Section(source, title.strip(), chunk))
    return result


def load(folder=HANDBOOK, max_chars=300):
    sections = []
    for file in sorted(Path(folder).glob("*.md")):
        text = file.read_text(encoding="utf-8")
        sections += split_markdown(text, file.name, max_chars)
    return sections


def whole_sections(folder=HANDBOOK):
    """ID and complete text per heading, without splitting."""
    return {s.id: s.text for s in load(folder, max_chars=10_000)}


if __name__ == "__main__":
    sections = whole_sections()
    print(f"{len(sections)} sections, for example:")
    for section_id in list(sections)[:3]:
        print(" ", section_id)
