# /// script
# requires-python = ">=3.12"
# dependencies = ["pypdf==7.3.1", "python-docx==1.2.0", "beautifulsoup4==4.15.0",
#                 "pandas==3.1.2", "httpx==0.29.0", "numpy==2.5.5",
#                 "sentence-transformers==6.3.0"]
# ///
"""Loading and cleaning other sources (lesson 2.6).

Usage in this folder: uv run sources.py pdf
  pdf --raw | pdf --regex   one page raw or with the first regex attempt
  measure [raw cleaned headings markdown]   how often the right chunk comes first
  files   Word, HTML, database and table as sections
  web     a small website: robots.txt, crawler, API
  all     all sources together, without duplicates
"""
import json
import re
import sqlite3
import sys
import textwrap
import threading
import time
import unicodedata
import urllib.robotparser
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"
HANDBOOK = HERE.parents[1] / "handbook"
TEST_SET = HERE.parents[1] / "03-measure-first" / "3.1-test-set" / "test_set.jsonl"
# the same six files that examples/handbook.pdf is set from
FILES = ["leave.md", "work.md", "travel.md", "it.md", "office.md", "learning.md"]
WIDTH = 86  # characters per line, so that nothing wraps in the recording terminal

# Splitting comes unchanged from 2.4 (as in 2.5: folder appended to sys.path)
sys.path.append(str(HERE.parent / "2.4-answer"))
from load import split_markdown, split_sentences  # noqa: E402


@dataclass
class Section:
    source: str
    title: str
    text: str
    page: int | None = None  # metadata: everything that says something about the text
    date: str | None = None
    owner: str | None = None
    access: str = "all"


# ---------- Cleaning ----------

def clean(text):
    """Normalizes characters (NFKC, for example the ligature ﬁ to fi), joins whitespace."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def regex_only(text):
    """The first attempt: remove page number and whitespace with regular expressions."""
    text = re.sub(r"Page \d+ of \d+", "", text)  # \d+: one or more digits
    return re.sub(r"\s+", " ", text).strip()  # \s+: spaces and line breaks


def heal_hyphens(text):
    """Joins words again that justified text split at the end of a line.

    Not perfect: "part-time" split after its own hyphen would become "parttime". Only a
    word list tells the two cases apart; in our handbook the case does not occur.
    """
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # phish-ing: phishing
    return re.sub(r"(\w)-\n(\w)", r"\1-\2", text)  # Two-Factor and F-17 stay as they are


def without_digits(line):
    return re.sub(r"\d+", "#", line)


def header_and_footer(pages):
    """Lines that stand at the very top or bottom of at least half of the pages."""
    if len(pages) < 2:
        return set()
    counter = Counter()
    for lines in pages:
        if lines:
            counter.update({without_digits(lines[0]), without_digits(lines[-1])})
    at_least = max(2, len(pages) / 2)  # with two pages it must be on both
    return {line for line, n in counter.items() if n >= at_least}


# ---------- PDF ----------

def lines_with_size(page):
    """The lines of a page from top to bottom, each with its font size."""
    pieces = {}

    def remember(text, cm, tm, font, size):  # pypdf calls this for every piece of text
        if text.strip("\n"):
            height = round(cm[5] + tm[5] * cm[3])
            size = round(size * tm[0], 1)  # tm[0]: how much the font is scaled
            pieces.setdefault(height, []).append((size, text.strip("\n")))

    page.extract_text(visitor_text=remember)
    lines = []
    for height in sorted(pieces, reverse=True):
        line = "".join(t for _, t in pieces[height]).strip()
        if line:
            lines.append((max(s for s, _ in pieces[height]), line))
    return lines


def font_sizes(pages):
    """The most common size is body text; larger ones are headings, the largest first."""
    characters = Counter()
    for lines in pages:
        for size, line in lines:
            characters[size] += len(line)
    text = characters.most_common(1)[0][0]
    return text, sorted((s for s in characters if s > text), reverse=True)


def read_pdf(path):
    """PDF into sections: without header and footer, without hyphenation, with headings."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    info = reader.metadata  # title, author, date, if the PDF brings them along
    date = owner = None
    if info:
        owner = info.author
        if info.creation_date:
            date = info.creation_date.date().isoformat()
    pages = [lines_with_size(p) for p in reader.pages]
    remove = header_and_footer([[line for _, line in lines] for lines in pages])
    _, headings = font_sizes(pages)
    sections, title, page, parts = [], None, None, []

    def finish():
        if title and parts:
            text = clean(heal_hyphens("\n".join(parts)))
            sections.append(Section(Path(path).name, title, text, page, date, owner))

    for number, lines in enumerate(pages, 1):
        for size, line in lines:
            if without_digits(line) in remove:
                continue
            if size in headings:
                finish()
                title, page, parts = line, number, []
            else:
                parts.append(line)
    finish()
    return sections


def pages_without_text(path):
    """Pages that pypdf gets no text from: usually scanned, they need OCR (8.4)."""
    from pypdf import PdfReader

    pages = PdfReader(path).pages
    return [n for n, p in enumerate(pages, 1) if not p.extract_text().strip()]


# ---------- Word, HTML, database, table ----------

def table_as_sentences(rows):
    """The first row holds the column names; every other row becomes "Column: value, …"."""
    head, *rest = rows
    return [", ".join(f"{k}: {v}" for k, v in zip(head, row)) + "." for row in rest]


def read_word(path):
    """Paragraphs and tables in the order of the document, split at headings."""
    import docx
    from docx.table import Table

    doc = docx.Document(path)
    info = doc.core_properties
    date = info.created.date().isoformat() if info.created else None
    sections, title, parts = [], None, []

    def finish():
        if title and parts:
            sections.append(Section(Path(path).name, title, clean(" ".join(parts)),
                                    date=date, owner=info.author))

    for block in doc.iter_inner_content():  # .paragraphs alone would leave out the tables
        if isinstance(block, Table):
            rows = [[cell.text for cell in row.cells] for row in block.rows]
            parts += table_as_sentences(rows)
        elif block.style.name.startswith("Heading"):  # a heading by its paragraph style
            finish()
            title, parts = block.text, []
        elif block.text.strip():
            parts.append(block.text)
    finish()
    return sections


REMOVE = ["script", "style", "nav", "header", "footer"]  # same on every page, no content


def read_html(html, source):
    """Only the content: menu, cookie notice, footer removed; one section per <h2>."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    metas = soup.find_all("meta", attrs={"name": True})  # for example <meta name="date" …>
    info = {m["name"]: m.get("content") for m in metas}
    content = soup.find("main")  # the main part, if the page marks it
    if content is None:  # otherwise throw away what is the same on every page
        for tag in soup.find_all(REMOVE) + soup.select(".cookie"):
            tag.decompose()
        content = soup
    sections = []
    for h2 in content.find_all("h2"):
        parts = []
        for sibling in h2.find_next_siblings():
            if sibling.name in ("h1", "h2"):
                break
            parts.append(sibling.get_text(" ", strip=True))
        sections.append(Section(source, h2.get_text(strip=True), clean(" ".join(parts)),
                                date=info.get("date"), owner=info.get("author")))
    return sections


def read_forms(path, owner="HR Department"):
    """Every row of the table forms becomes a sentence from a fixed template."""
    db = sqlite3.connect(path)
    rows = db.execute("SELECT number, purpose FROM forms ORDER BY number").fetchall()
    db.close()
    return [Section(Path(path).name, f"Form {number}",
                    f"You need form {number} for {purpose}.", owner=owner)
            for number, purpose in rows]


def read_table(path, title, owner=None):
    """CSV with pandas; every row with its column names, the table becomes one section."""
    import pandas as pd

    table = pd.read_csv(path, sep=";")  # without sep, pandas reads one single column
    rows = [list(table.columns)] + table.astype(str).values.tolist()
    text = " ".join(table_as_sentences(rows))
    return [Section(Path(path).name, title, text, owner=owner)]


# ---------- Website ----------

NAME = "northwind-loader"  # how our program introduces itself to the website (user agent)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):  # no line per request in the terminal
        pass


@contextmanager
def website(folder, port=0):
    """A small web server on your own computer, only for the demonstration.

    With `with website(folder) as base:` it runs as long as the block runs; port 0 means:
    the computer picks a free one.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 partial(QuietHandler, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def may_fetch(url, name=NAME):
    """Asks robots.txt: is the page allowed, and how long to wait between requests?"""
    import httpx

    response = httpx.get(urljoin(url, "/robots.txt"), headers={"User-Agent": name},
                         timeout=10)
    if response.status_code >= 500:  # website broken: then everything counts as forbidden
        return False, None
    rules = urllib.robotparser.RobotFileParser()
    rules.parse(response.text.splitlines() if response.status_code < 400 else [])  # no
    return rules.can_fetch(name, url), rules.crawl_delay(name)  # robots.txt: all allowed


LAST = {}  # per website: when we last fetched from it


def fetch(url, name=NAME):
    """Fetches an address only if robots.txt allows it; waits for the crawl delay first."""
    import httpx

    allowed, pause = may_fetch(url, name)
    if not allowed:
        return None
    site = urljoin(url, "/")
    wait = LAST.get(site, 0) + (pause or 0) - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    response = httpx.get(url, headers={"User-Agent": name}, timeout=10)
    LAST[site] = time.monotonic()
    response.raise_for_status()
    return response


def load_web_page(url, name=NAME):
    """One page as sections; a forbidden page is not fetched at all."""
    response = fetch(url, name)
    return [] if response is None else read_html(response.text, url)


def links(html, url):
    """All links of a page that stay on the same website, as full addresses."""
    from bs4 import BeautifulSoup

    site = urljoin(url, "/")
    found = [urljoin(url, a["href"]).split("#")[0]
             for a in BeautifulSoup(html, "html.parser").find_all("a", href=True)]
    return [link for link in dict.fromkeys(found) if link.startswith(site)]


def crawl(start, name=NAME, at_most=20):
    """Follows the links from the start page; returns sections and a log.

    The log has the number of sections per address; None means: forbidden.
    """
    open_, seen, sections, log = [start], set(), [], []
    while open_ and len(seen) < at_most:
        url = open_.pop(0)
        if url in seen:
            continue
        seen.add(url)
        response = fetch(url, name)
        if response is None:
            log.append((url, None))
            continue
        new = read_html(response.text, url)
        sections += new
        log.append((url, len(new)))
        open_ += links(response.text, url)
    return sections, log


FIELDS = {"absence": "Absence", "amount_gbp": "Allowance in GBP"}


def read_api(url, title, fields, name=NAME):
    """JSON from an API: make the field names readable, every entry one sentence."""
    response = fetch(url, name)
    if response is None:
        return []
    data = response.json()  # the JSON text becomes dictionaries and lists
    rows = [list(fields.values())]
    rows += [[entry[field] for field in fields] for entry in data["entries"]]
    return [Section(url, title, " ".join(table_as_sentences(rows)),
                    date=data.get("as_of"), owner=data.get("owner"))]


# ---------- Duplicates ----------

def normal_form(text):
    """Only the words, in lower case: punctuation and capital letters do not count."""
    return " ".join(re.findall(r"\w+", text.lower()))


def without_duplicates(sections):
    """If a text appears more than once, the newer version stays (date), else the first."""
    best = {}
    for s in sections:
        key = normal_form(s.text)
        if key not in best or (s.date or "") > (best[key].date or ""):
            best[key] = s
    return [s for s in sections if best[normal_form(s.text)] is s]


def load_all(base):
    """All example sources in one list; base is the address of the website."""
    return (read_pdf(EXAMPLES / "handbook.pdf")
            + read_word(EXAMPLES / "travel-expenses.docx")
            + read_forms(EXAMPLES / "northwind.db")
            + read_table(EXAMPLES / "hotels.csv", "Hotel costs per night", "Travel Office")
            + load_web_page(base + "/travel.html")
            + read_api(base + "/api/meal-allowance.json", "Meal allowances", FIELDS))


def all_sources(base):
    return without_duplicates(load_all(base))


# ---------- Measuring: the three stages against the Markdown ----------

def raw_text(path):
    from pypdf import PdfReader

    return "\n".join(p.extract_text() for p in PdfReader(path).pages)


def cleaned_text(path):
    """Stage two: header and footer removed, hyphenation healed, still without headings."""
    from pypdf import PdfReader

    pages = [[line.rstrip() for line in p.extract_text().splitlines()]
             for p in PdfReader(path).pages]
    remove = header_and_footer([[line.strip() for line in lines] for lines in pages])
    keep = [line for lines in pages for line in lines
            if without_digits(line.strip()) not in remove]
    return clean(heal_hyphens("\n".join(keep)))


def section_chunks(sections, max_chars=300):
    """As in 2.3: split long sections by sentences; the title comes before every chunk."""
    return [f"{s.title}: {c}"
            for s in sections for c in split_sentences(s.text, max_chars)]


def markdown_chunks():
    result = []
    for file in FILES:
        markdown = (HANDBOOK / file).read_text(encoding="utf-8")
        result += [f"{s.title}: {s.text}" for s in split_markdown(markdown, file)]
    return result


def test_set_questions():
    """Test set questions (lesson 3.1) answered by one section of the six files."""
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    return [q for q in questions
            if len(q["sources"]) == 1 and q["sources"][0].split("#")[0] in FILES]


def contains(chunk, keywords):
    """Are all keywords in the chunk as whole words? "IT" does not count inside "with"."""
    text = chunk.casefold()
    return all(re.search(rf"(?<!\w){re.escape(w.casefold())}(?!\w)", text)
               for w in keywords)


def first_place(chunks, questions, embed):
    """At which rank is the first chunk that contains all keywords of the question?"""
    vectors = embed(chunks)
    per_question = []
    for q, query in zip(questions, embed([q["question"] for q in questions])):
        order = np.argsort(-(vectors @ query))
        rank = next((r for r, i in enumerate(order, 1)
                     if contains(chunks[i], q["keywords"])), None)
        per_question.append({"question": q["question"], "rank": rank,
                             "top": chunks[order[0]]})
    return {"rank_1": sum(q["rank"] == 1 for q in per_question),
            "top_3": sum(q["rank"] is not None and q["rank"] <= 3 for q in per_question),
            "per_question": per_question}


HEADER_FOOTER = r"Northwind Ltd · Employee Handbook|Page \d+ of \d+"
HYPHENATED = r"\w- [a-z]"  # "phish- ing": a word split at the end of a line


def defects(chunks):
    """How many chunks contain a header or footer, how many words stayed split."""
    header_footer = sum(bool(re.search(HEADER_FOOTER, c)) for c in chunks)
    split = sum(len(re.findall(HYPHENATED, c)) for c in chunks)
    return header_footer, split


def compare(before, after):
    """Per question: how often first after but not before, and the other way round."""
    pairs = list(zip(before, after))
    better = sum(a["rank"] == 1 and b["rank"] != 1 for b, a in pairs)
    worse = sum(b["rank"] == 1 and a["rank"] != 1 for b, a in pairs)
    return better, worse


# ---------- Commands ----------

PAGE = 5  # the page the demonstration shows


def wrap(text, indent=""):
    """Wrap at WIDTH, never at a hyphen (otherwise it would look like hyphenation)."""
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent,
                         break_on_hyphens=False)


def show(text, indent="   "):
    print(wrap(text, indent))


def show_pdf(kind, page=PAGE):
    pdf = EXAMPLES / "handbook.pdf"
    if kind in ("--raw", "--regex"):
        from pypdf import PdfReader

        text = PdfReader(pdf).pages[page - 1].extract_text()
        print(text if kind == "--raw" else wrap(regex_only(text)))
        return
    sections = [s for s in read_pdf(pdf) if s.page == page]
    s = sections[0]
    print(f"{s.source} · date {s.date} · owner {s.owner} · access {s.access}\n")
    for s in sections:
        print(f"Page {s.page} · {s.title}")
        show(s.text)
    empty = pages_without_text(pdf)
    print(f"\nPages without text (need OCR): {empty or 'none'}")


READINGS = {"raw": "PDF raw", "cleaned": "cleaned",
            "headings": "with headings", "markdown": "Markdown files"}


def chunks_for(reading):
    pdf = EXAMPLES / "handbook.pdf"
    if reading == "raw":
        return split_sentences(" ".join(raw_text(pdf).split()), 300)
    if reading == "cleaned":
        return split_sentences(cleaned_text(pdf), 300)
    if reading == "headings":
        return section_chunks(read_pdf(pdf))
    return markdown_chunks()


def measure(readings):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    questions = test_set_questions()
    print(f"{len(questions)} questions from the test set, one source each\n")
    print(f"{'Reading':<18} {'Chunks':>6} {'Rank 1':>8} {'in the top 3':>13}"
          "  better / worse than raw")
    raw, content = None, []
    for reading in readings:
        found = chunks_for(reading)
        e = first_place(found, questions, embed)
        if reading == "raw":
            raw, versus = e["per_question"], "–"
        else:
            versus = "{} / {}".format(*compare(raw, e["per_question"])) if raw else ""
        print(f"{READINGS[reading]:<18} {len(found):>6} {e['rank_1']:>8} {e['top_3']:>13}"
              f"  {versus:^23}")
        content.append((READINGS[reading], *defects(found)))
    print(f"\n{'What is in the chunks':<24} {'with header or footer':>22}"
          f" {'split words':>12}")
    for name, header_footer, split in content:
        print(f"{name:<24} {header_footer:>22} {split:>12}")


def show_files():
    travel = (EXAMPLES / "web" / "travel.html").read_text(encoding="utf-8")
    hotels = read_table(EXAMPLES / "hotels.csv", "Hotel costs per night", "Travel Office")
    sources = [read_word(EXAMPLES / "travel-expenses.docx"),
               read_html(travel, "travel.html"), read_forms(EXAMPLES / "northwind.db"),
               hotels]
    for number, sections in enumerate(sources):
        s = sections[0]
        date = f" · date {s.date}" if s.date else ""
        print(("\n" if number else "") + f"{s.source}{date} · owner {s.owner}")
        for s in sections:
            show(f"{s.title}: {s.text}")


def show_web():
    robots = (EXAMPLES / "web" / "robots.txt").read_text(encoding="utf-8")
    print("robots.txt of the website:")
    for line in robots.splitlines():
        print("   " + line)
    with website(EXAMPLES / "web") as base:
        print(f"\nThe crawler starts at {base}/ as {NAME}")
        start = time.monotonic()
        sections, log = crawl(base + "/")
        duration = time.monotonic() - start
        for url, count in log:
            path = url[len(base):]
            if count is None:
                print(f"   {path:<24} forbidden, not fetched")
                continue
            titles = ", ".join(s.title for s in sections if s.source == url)
            print(f"   {path:<24} {count} sections {titles}".rstrip())
        fetched = sum(count is not None for _, count in log)
        print(f"   {fetched} pages fetched in {duration:.1f} s, waiting in between")
        api = read_api(base + "/api/meal-allowance.json", "Meal allowances", FIELDS)
    print("\nAPI /api/meal-allowance.json")
    for s in api:
        print(f"{s.title} · as of {s.date} · owner {s.owner}")
        show(s.text)


def show_all():
    with website(EXAMPLES / "web") as base:
        before = load_all(base)
    print(f"{'Source':<20} {'Sections':>10}  {'Date':<11} Owner")
    for source in dict.fromkeys(s.source for s in before):
        found = [s for s in before if s.source == source]
        name = source.rsplit("/", 1)[-1]
        first = found[0]
        print(f"{name:<20} {len(found):>10}  {first.date or '–':<11} {first.owner}")
    after = without_duplicates(before)
    gone = [s for s in before if s not in after]
    twice = ", ".join(f"{s.title} ({s.source})" for s in gone)
    print(f"\ntogether {len(before)}, duplicates {len(gone)}: {twice}")
    print(f"remaining {len(after)}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "pdf"
    more = sys.argv[2:]
    if command == "pdf" and more in ([], ["--raw"], ["--regex"]):
        show_pdf(more[0] if more else None)
    elif command == "measure" and all(reading in READINGS for reading in more):
        measure(more or list(READINGS))
    elif command == "files":
        show_files()
    elif command == "web":
        show_web()
    elif command == "all":
        show_all()
    else:
        print(__doc__)
