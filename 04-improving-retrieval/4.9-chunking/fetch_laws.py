"""Downloads the eight employment laws as XML and turns them into Markdown.

Layout of every file: # Law (short name), ## Part or heading, ### Regulation n Title (or
Section n Title), below it the paragraphs.
Left out: introductory text, schedules, notes on amendments, repealed provisions, and
text that only changes other laws. Of two long texts we keep the parts that match the
eight German laws of the original course: the rules on working time and annual leave, and
the core of unfair dismissal (see KEEP).

Writes to laws_new/ and reports what changed compared with laws/.
laws/ stays unchanged: the test set fits the texts from 21 December 2026.

    uv run python fetch_laws.py
"""
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent
ADDRESS = "https://www.legislation.gov.uk/{}/data.xml"
LAWS = {  # file name: (address on legislation.gov.uk, short name)
    "working_time": ("uksi/1998/1833", "WTR"),
    "maternity_leave": ("uksi/1999/3312", "MPL"),
    "part_time": ("uksi/2000/1551", "PTW"),
    "fixed_term": ("uksi/2002/2034", "FTE"),
    "carers_leave": ("uksi/2024/251", "CLR"),
    "employment_particulars": ("ukpga/1996/18/part/I", "ERA"),
    "unfair_dismissal": ("ukpga/1996/18/part/X", "ERA"),
    "sick_pay": ("ukpga/1992/4/part/XI", "SSCBA"),
}
KEEP = {  # only these parts or headings; the other laws stay whole
    "working_time": {"Part I", "Part II"},
    "unfair_dismissal": {"The right", "Dismissal", "Fairness", "Exclusion of right",
                         "Introductory", "Compensation"},
}
NS = "{http://www.legislation.gov.uk/namespaces/legislation}"
DC = "{http://purl.org/dc/elements/1.1/}"
SKIP = {"CommentaryRef", "FootnoteRef", "BlockAmendment", "Tabular"}
GROUPS = {"Part", "Chapter", "Pblock", "PsubBlock"}
REPEALED = re.compile(r"^[\s.…]*$")  # "..." stands where text was repealed


def name(element) -> str:
    return element.tag.removeprefix(NS)


def flat(text: str) -> str:
    return " ".join(text.split())


def text_of(element) -> str:
    """The text of an element on one line, without references to notes."""
    parts = []

    def walk(e):
        if name(e) in SKIP:
            return
        if name(e) == "Character":  # in these laws only the non-breaking space
            parts.append(" ")
        if e.text:
            parts.append(e.text)
        for child in e:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(element)
    # a removed reference leaves a space: "regulation 13 , 13A" → "regulation 13, 13A"
    return re.sub(r" (?=[,;:)]|\.(?:\s|$))", "", flat("".join(parts)))


def lines_of(element, number: str = "") -> list[str]:
    """One line per piece of text: "(1) ...", "(a) ...", "(i) ..."; a list item gets its own
    line as well. number is the label of the element, for example "(2)"."""
    lines = []
    for child in element:
        kind = name(child)
        if kind in SKIP or kind in ("Pnumber", "Title", "Number"):
            continue
        if kind == "Text":
            text = text_of(child)
            if not REPEALED.match(text):
                lines.append(text)
        elif kind in ("P2", "P3", "P4", "P5"):
            label = f"({text_of(child.find(f'{NS}Pnumber'))})"
            lines += lines_of(child, label)
        else:  # P2para, ListItem, Para, lists and other containers
            lines += lines_of(child)
    if number and lines:
        lines[0] = f"{number} {lines[0]}"
    elif number and not lines:
        return []
    return lines


def paragraphs(p1) -> list[str]:
    """The paragraphs of a regulation or section: each "(1)" starts a new one; "(a)" and
    list items stay in it, on their own lines."""
    blocks = []
    for child in p1.find(f"{NS}P1para"):
        kind = name(child)
        if kind in SKIP:
            continue
        if kind == "P2":
            label = f"({text_of(child.find(f'{NS}Pnumber'))})"
            lines = lines_of(child, label)
        else:
            lines = lines_of(child) if kind != "Text" else [text_of(child)]
            lines = [x for x in lines if not REPEALED.match(x)]
            if blocks and lines and kind != "Text":  # list after "In these Regulations—"
                blocks[-1] += lines
                continue
        if lines:
            blocks.append(lines)
    return ["\n".join(b) for b in blocks]


def normal_case(text: str) -> str:
    """"PART II" → "Part II";
    "GENERAL AND INTERPRETATION" → "General and interpretation"."""
    if not text.isupper():
        return text
    first, _, rest = text.partition(" ")
    if first in ("PART", "CHAPTER"):
        return f"{first.capitalize()} {rest}"
    return text.capitalize()


def heading(group) -> list[str]:
    """Number and title of a part, chapter or heading: ["Part II", "Working time"]."""
    number, title = group.find(f"{NS}Number"), group.find(f"{NS}Title")
    words = [normal_case(text_of(x)) for x in (number, title) if x is not None]
    return [w for w in words if w]


def convert(xml: bytes, short: str, keep: set[str] | None = None) -> str:
    """XML of a law → Markdown."""
    root = ET.fromstring(xml)
    title = root.findtext(f".//{DC}title").strip()
    word = "Section" if root.find(f"{NS}Primary") is not None else "Regulation"
    lines = [f"# {title} ({short})", ""]

    def walk(element, path):
        for child in element:
            kind = name(child)
            if kind in GROUPS:
                inner = [*path, *heading(child)]
                has_provisions = child.find(f"{NS}P1group") is not None
                if has_provisions and (keep is None or keep & set(inner)):
                    lines.extend([f"## {' · '.join(inner)}", ""])
                walk(child, inner)
            elif kind == "P1group" and (keep is None or keep & set(path)):
                group_title = text_of(child.find(f"{NS}Title")).rstrip(".")
                for p1 in child.findall(f"{NS}P1"):
                    number = text_of(p1.find(f"{NS}Pnumber")).rstrip(".")
                    body = paragraphs(p1)
                    if body:
                        lines.extend([f"### {word} {number} {group_title}", ""])
                        for paragraph in body:
                            lines.extend([paragraph, ""])

    walk(root.find(f".//{NS}Body"), [])
    return "\n".join(lines).rstrip() + "\n"


def differences(new: Path, old: Path) -> list[str]:
    messages = []
    for p in sorted(new.glob("*.md")):
        o = old / p.name
        if not o.exists():
            messages.append(f"{p.name} missing in {old.name}")
        elif o.read_text(encoding="utf-8") != p.read_text(encoding="utf-8"):
            messages.append(f"{p.name} changed")
    return messages


def main(target: Path = HERE / "laws_new", archive: Path | None = None):
    """archive: folder with <file name>.xml instead of the download (for tests without
    a network)."""
    if target.resolve() == (HERE / "laws").resolve():
        sys.exit("laws/ stays unchanged; please choose another target folder.")
    target.mkdir(parents=True, exist_ok=True)
    for file, (address, short) in LAWS.items():
        if archive:
            xml = (archive / f"{file}.xml").read_bytes()
        else:
            with urllib.request.urlopen(ADDRESS.format(address), timeout=120) as answer:
                xml = answer.read()
        md = convert(xml, short, KEEP.get(file))
        (target / f"{file}.md").write_text(md, encoding="utf-8")
        print(f"{file:<24}{md.count(chr(10) + '### '):4} provisions")
    messages = differences(target, HERE / "laws")
    print("\n".join(messages) or "no differences to laws/")


if __name__ == "__main__":
    main()
