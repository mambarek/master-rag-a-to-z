"""A cross-encoder by hand: question and text become one pair, out comes one number."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from document import load_chunks
from index import embedding_text
from rerank import EXAMPLE, MODEL

SECTIONS = ["Annual Leave", "Requesting Leave", "Parental Leave"]  # correct, then hybrid 1 and 2


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    model.eval()  # only apply it, don't train it
    chunks = load_chunks()
    for name in SECTIONS:
        chunk = next(c for c in chunks if c.provenance.endswith(name))
        inputs = tokenizer(EXAMPLE, embedding_text(chunk), return_tensors="pt")
        if name == SECTIONS[0]:
            print("Input:", tokenizer.decode(inputs["input_ids"][0])[:90], "…")
        with torch.no_grad():  # no gradients: we only score
            number = model(**inputs).logits[0, 0].item()
        print(f"{number:6.2f}  {chunk.provenance}")


if __name__ == "__main__":
    main()
