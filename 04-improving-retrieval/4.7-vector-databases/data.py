"""Chunks and test questions, embedded once with bge-m3: the same vectors for everyone."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from document import load_chunks

TEST_SET = Path(__file__).with_name("test_set.jsonl")
MODEL = "BAAI/bge-m3"  # our model since 2.2: 1024 numbers per vector


@dataclass
class Data:
    chunks: list                    # the 47 chunks from document.py, as since 4.2
    vectors: np.ndarray             # one vector per chunk, brought to length one
    questions: list                 # the test questions that have a source
    question_vectors: np.ndarray    # one vector per question, in the order of questions


def key(chunk):
    """File and section, the way the test set names the correct source."""
    return f"{chunk.source}#{chunk.sections[0]}"


def embedding_text(chunk):
    """The provenance line stands above the text, if there is one (as since 4.2)."""
    if chunk.provenance:
        return f"{chunk.provenance}\n{chunk.text}"
    return chunk.text


def read_test_set():
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    return [q for q in questions if q["sources"]]


def load_model():
    from sentence_transformers import SentenceTransformer  # slow import, so only here

    return SentenceTransformer(MODEL)


def load_data(model=None):
    model = model or load_model()
    chunks, questions = load_chunks(), read_test_set()
    texts = [embedding_text(c) for c in chunks]
    vectors = model.encode_document(texts, normalize_embeddings=True)
    question_texts = [q["question"] for q in questions]
    question_vectors = model.encode_query(question_texts, normalize_embeddings=True)
    # float32: FAISS wants the numbers this way, 4 bytes per number as in 4.6
    vectors = vectors.astype(np.float32)
    question_vectors = question_vectors.astype(np.float32)
    return Data(chunks, vectors, questions, question_vectors)
