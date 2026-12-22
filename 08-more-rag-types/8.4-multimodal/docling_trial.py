# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["docling==2.158.0", "python-dotenv==1.2.4", "torch==2.15.0"]
# ///
"""New in 8.4: Docling as a tool from practice. It reads a page as an image (layout, OCR,
tables) and has images on the page described by the vision model in Ollama.

An environment of its own, like LightRAG in 8.3: the header lines above name the package
(PEP 723). On the first call Docling downloads its models for layout and OCR. torch is
pinned: torch 2.16 refuses to load the OCR model of RapidOCR (old checkpoint format).

  uv run docling_trial.py                          # B1 and B3, about half a minute
  uv run docling_trial.py images/b2_table.png
"""
import argparse
import os
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv

FOLDER = Path(__file__).parent
DEFAULT = ("images/b1_form.png", "images/b3_chart.png")
PROMPT = ("Describe this image in two sentences. If it is a chart, list afterwards every value "
          "you read, each on its own line in the form \"Label: value\".")


def vlm_model():
    load_dotenv()
    return os.environ.get("VLM_MODEL", "qwen3-vl:8b-instruct")


def address():
    """The same server as in multimodal.py: LLM_BASE_URL, without a value Ollama."""
    load_dotenv()
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
    return base.rstrip("/") + "/chat/completions"


def options():
    """OCR in English; every image Docling finds on the page goes to Ollama.
    enable_remote_services allows Docling to call a service over the network."""
    from docling.datamodel.pipeline_options import (OcrAutoOptions, PdfPipelineOptions,
                                                    PictureDescriptionApiOptions)

    values = PdfPipelineOptions()
    values.do_ocr = True
    values.ocr_options = OcrAutoOptions(lang=["en"])
    values.do_picture_description = True
    values.enable_remote_services = True
    values.generate_picture_images = True
    values.images_scale = 2
    values.picture_description_options = PictureDescriptionApiOptions(
        url=address(), params={"model": vlm_model(), "temperature": 0, "max_tokens": 500},
        prompt=PROMPT, timeout=180)
    return values


def without_foreign_warnings():
    """Two warnings from packages that Docling uses, with the full path on your computer.
    They mean nothing for us, so they are off; all other warnings stay."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", message="Using padding='same'", category=UserWarning)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", default=DEFAULT)
    args = parser.parse_args()
    without_foreign_warnings()
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, ImageFormatOption

    converter = DocumentConverter(
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=options())})
    for file in args.files:
        start = time.perf_counter()
        document = converter.convert(FOLDER / file).document
        print(f"== {file}: {time.perf_counter() - start:.1f} s, "
              f"{len(document.pictures)} image(s) found")
        print(document.export_to_markdown())


if __name__ == "__main__":
    main()
