# /// script
# requires-python = ">=3.12"
# dependencies = ["typst==0.15.2", "pypdf==7.3.1", "python-docx==1.2.0"]
# ///
"""Builds the example files for lesson 2.6 (made automatically, content from the handbook).

Usage in this folder: uv run make_examples.py
Result in examples/: handbook.pdf, travel-expenses.docx, northwind.db, hotels.csv and web/
(a small intranet with robots.txt and an API).
You do not need to run this; the files are already in the repository. The script shows how
they were made.
"""
import json
import re
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
HANDBOOK = HERE.parents[1] / "handbook"
# without purchasing.md (injected text, lesson 5.3) and hr.md (for the HR department only)
FILES = ["leave.md", "work.md", "travel.md", "it.md", "office.md", "learning.md"]

# Typst sets the PDF like a word processor: justified text, hyphenation, header and footer.
# A5, so that one line of the raw text fits into the terminal; chapters without page breaks,
# so that sentences and tables run across page boundaries as in real PDFs
HEAD = r"""
#set document(title: "Employee Handbook", author: "Northwind HR Department",
  date: datetime(year: 2026, month: 3, day: 1))
#set page(paper: "a5", margin: (x: 1.7cm, top: 2.0cm, bottom: 2.2cm),
  header: [#set text(9pt); Northwind Ltd · Employee Handbook #h(1fr) As of 1 March 2026],
  footer: context [#set text(9pt); #h(1fr) Page #counter(page).display() of
    #counter(page).final().first() #h(1fr)])
#set text(lang: "en", region: "gb", size: 11pt, hyphenate: true,
  costs: (widow: 0%, orphan: 0%))
#set par(justify: true)
#show heading.where(level: 1): it => { v(0.6em); set text(18pt); it; v(0.4em) }
#show heading.where(level: 2): it => { set text(13pt); v(0.3em); it }
"""

MEALS = ("For travel days there is a meal allowance: £14 for more than eight hours away, "
         "£28\nfor a full day.")
MEALS_TABLE = """For travel days there is a meal allowance:

#table(columns: 2, align: (left, right),
  table.header(repeat: false, [*Absence*], [*Allowance*]),
  [more than eight hours], [£14], [full day], [£28])
"""

FORMS = [("F-17", "claiming travel expenses"),
         ("F-24", "applying to work from abroad"),
         ("F-31", "applying for training leave")]

HOTELS = ("Location;Limit per night in GBP\n"
          "London;150\nEdinburgh;150\nManchester;150\nother places in the UK;120\n")

# menu on every page of the intranet; the crawler in sources.py follows these links
MENU = """<header><nav><a href="/">Home</a> <a href="/travel.html">Travel</a>
<a href="/internal/salaries.html">Salaries</a></nav></header>"""

HOME_PAGE = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Northwind Intranet</title></head>
<body>
{MENU}
<main><h1>Welcome to the intranet</h1><p>Choose an area above.</p></main>
</body></html>
"""

WEB_PAGE = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Travel · Northwind Intranet</title>
<meta name="author" content="HR Department"><meta name="date" content="2026-03-15">
<script>window.stats = {{page: "travel"}};</script>
<style>nav a {{ margin: 0 8px; }}</style></head>
<body>
{MENU}
<div class="cookie">We use cookies. <button>Accept all</button></div>
<main>
<h1>Business Travel</h1>
<h2>Rail and Air</h2>
<p>Standard class rail travel is reimbursed in full. First class is only allowed for
journeys of more than four hours. Flights within the UK are only allowed if the train
journey takes longer than six hours.</p>
<h2>Hotel</h2>
<p>For one night in the UK, Northwind reimburses up to £120, in London, Edinburgh and
Manchester up to £150.</p>
<p>Book through the travel portal if you can; then the company pays directly.</p>
</main>
<footer>Terms · Privacy · © Northwind Ltd</footer>
</body></html>
"""

ROBOTS = "User-agent: *\nDisallow: /internal/\nCrawl-delay: 2\n"
INTERNAL = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Salaries · Northwind Intranet</title></head>
<body>
{MENU}
<main><h2>Salaries</h2><p>For the HR department only.</p></main>
</body></html>
"""

# The API of the travel expenses system: field names for programs, not for people
API = {"as_of": "2026-03-01", "owner": "Travel Office",
       "entries": [{"absence": "more than eight hours", "amount_gbp": 14},
                   {"absence": "full day", "amount_gbp": 28}]}


def escape(text):
    """Escapes characters that mean something in Typst, in running text."""
    return re.sub(r"([#$_<>@`\\\[\]*])", r"\\\1", text)


def as_typst(markdown):
    markdown = re.sub(r"<!--.*?-->\n?", "", markdown)
    markdown = markdown.replace(MEALS, "@TABLE@")
    lines = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            lines.append("== " + escape(line[3:]))
        elif line.startswith("# "):
            lines.append("= " + escape(line[2:]))
        else:
            lines.append(escape(line))
    return "\n".join(lines).replace(r"\@TABLE\@", MEALS_TABLE)


def hyphen_like_a_word_processor(pdf):
    """Typst stores the hyphen in the PDF as a soft hyphen (U+00AD).

    PDFs from a word processor give "-" at this point; this makes it the same here.
    """
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(pdf))
    for page in writer.pages:
        for font in page["/Resources"].get("/Font", {}).values():
            table = font.get_object().get("/ToUnicode")
            if table is not None:
                stream = table.get_object()
                stream.set_data(re.sub(rb"<00[Aa][Dd]>", b"<002D>", stream.get_data()))
    writer.write(pdf)


def build_pdf(handbook, target):
    import typst

    parts = [as_typst((handbook / f).read_text(encoding="utf-8")) for f in FILES]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "handbook.typ"
        source.write_text(HEAD + "\n\n".join(parts), encoding="utf-8")
        typst.compile(str(source), output=str(target))
    hyphen_like_a_word_processor(target)


def build_word(target):
    import docx

    doc = docx.Document()
    doc.core_properties.author = "HR Department"
    doc.core_properties.created = datetime(2026, 2, 1, 9, 0)
    header = doc.sections[0].header.paragraphs[0]
    header.text = "Northwind Ltd · Travel Expenses · As of 1 February 2026"
    doc.add_heading("Travel Expenses", level=1)
    doc.add_heading("Meals", level=2)
    doc.add_paragraph("For travel days there is a meal allowance:")
    table = doc.add_table(rows=3, cols=2)
    values = [("Absence", "Allowance"), ("more than eight hours", "£14"),
              ("full day", "£28")]
    for row, (left, right) in zip(table.rows, values):
        row.cells[0].text, row.cells[1].text = left, right
    doc.add_paragraph("If a meal is included in the hotel price, the allowance is reduced.")
    doc.add_heading("Hospitality", level=2)
    doc.add_paragraph("If you take customers out for a meal, Northwind reimburses up to "
                      "£60 per person.")
    doc.save(target)


def build_database(target):
    target.unlink(missing_ok=True)
    db = sqlite3.connect(target)
    db.execute("CREATE TABLE forms (number TEXT, purpose TEXT)")
    db.executemany("INSERT INTO forms VALUES (?, ?)", FORMS)
    db.commit()
    db.close()


def build_website(folder):
    (folder / "internal").mkdir(parents=True, exist_ok=True)
    (folder / "api").mkdir(exist_ok=True)
    (folder / "index.html").write_text(HOME_PAGE, encoding="utf-8")
    (folder / "travel.html").write_text(WEB_PAGE, encoding="utf-8")
    (folder / "robots.txt").write_text(ROBOTS, encoding="utf-8")
    (folder / "internal" / "salaries.html").write_text(INTERNAL, encoding="utf-8")
    json_text = json.dumps(API, ensure_ascii=False, indent=2) + "\n"
    (folder / "api" / "meal-allowance.json").write_text(json_text, encoding="utf-8")


def build_all(handbook, target):
    target.mkdir(parents=True, exist_ok=True)
    build_pdf(handbook, target / "handbook.pdf")
    build_word(target / "travel-expenses.docx")
    build_database(target / "northwind.db")
    (target / "hotels.csv").write_text(HOTELS, encoding="utf-8")
    build_website(target / "web")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "examples"
    build_all(HANDBOOK, target)
    for file in sorted(p for p in target.rglob("*") if p.is_file()):
        print(f"{file.relative_to(target)}: {file.stat().st_size:,} bytes")
