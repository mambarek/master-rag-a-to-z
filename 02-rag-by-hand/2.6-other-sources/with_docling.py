# /// script
# requires-python = ">=3.12"
# dependencies = ["docling==2.158.0", "numpy==2.5.5", "sentence-transformers==6.3.0"]
# ///
"""Optional (lesson 2.6, part 5): the same PDF with Docling, measured with the same search.

Usage in this folder: uv run with_docling.py
The first start downloads about 1 GB of packages and then the models of Docling.
"""
import time

from sources import (EXAMPLES, first_place, markdown_chunks, show, split_markdown,
                     test_set_questions)


def convert(pdf):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # Our PDF has real text: it needs no text recognition (OCR), which saves time
    options = PdfPipelineOptions(do_ocr=False)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    start = time.perf_counter()
    document = converter.convert(pdf).document
    duration = time.perf_counter() - start
    print(f"Conversion: {duration:.1f} s for {document.num_pages()} pages")
    return document.export_to_markdown()


def main():
    markdown = convert(EXAMPLES / "handbook.pdf")
    print("\nExcerpt from the Markdown:\n")
    begin = markdown.index("## Meals")
    print(markdown[begin:markdown.index("## Hospitality")].strip())
    chunks = [f"{s.title}: {s.text}" for s in split_markdown(markdown, "handbook.pdf")]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    questions = test_set_questions()
    print(f"\n{len(questions)} questions, right chunk in first place:")
    for name, found in [("Docling", chunks), ("Markdown files", markdown_chunks())]:
        result = first_place(found, questions, embed)
        show(f"{name}: {result['rank_1']} ({len(found)} chunks)")


if __name__ == "__main__":
    main()
