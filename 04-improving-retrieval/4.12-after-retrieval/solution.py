"""Solution to exercise 4.12: sentence filter with neighbouring sentence. As the sentence
filter from the video, but every sentence above the threshold brings the sentence before and
after it along. Does the filter lose the evidence less often then, and how many tokens does
that cost?

Usage (only bge-m3 and Qdrant, without a language model, about a minute):
  uv run python solution.py
"""
import after_retrieval as A  # lies next to it; appends the folders from 4.10 and 4.9

U = A.U
THRESHOLD = 0.5


def with_neighbours(keep: list[bool]) -> list[bool]:
    """A sentence also stays if the sentence directly before or after it stays."""
    return [any(keep[max(i - 1, 0):i + 2]) for i in range(len(keep))]


def neighbour_filter(parts, question_vector, vector_of: dict,
                     threshold: float) -> list[str]:
    """As A.sentence_filter, only with neighbours: header line and order stay, a part
    without a sentence above the threshold drops out."""
    chunks = []
    for _, _, part in parts:
        sentences = A.sentences(part.text)
        above = [float(vector_of[s] @ question_vector) >= threshold for s in sentences]
        kept = [s for s, k in zip(sentences, with_neighbours(above)) if k]
        if kept:
            chunks.append(U.with_header(part.header, " ".join(kept)))
    return chunks


def lines(run, threshold=THRESHOLD) -> list[str]:
    t = f"{threshold:.2f}"

    def neighbours(no):
        parts = A.parts_within_budget(run.large, run.lists[512][no - 1], A.BUDGET)
        return neighbour_filter(parts, run.question_vectors[no - 1], run.sentence_vectors(),
                                threshold)

    ways = {"budget 2,100": lambda no: run.chunks("best first", no),
            "budget 1,100": lambda no: run.chunks("budget 1,100", no),
            f"sentences ≥ {t}": lambda no: run.chunks(f"sentences ≥ {t}", no),
            "with neighbour": neighbours}
    n = len(run.questions)
    out = [f"{f'Context ({n} questions)':24}{'evidence in context':>20}"
           f"{'bge tokens avg':>16}"]
    for name, chunks_of in ways.items():
        inside, tokens = 0, 0
        for no, q in enumerate(run.questions, 1):
            chunks = chunks_of(no)
            inside += A.gold_no(chunks, q["evidence"]) is not None
            tokens += sum(U.tokens_of_text(c) for c in chunks)
        out.append(f"{name:24}{inside:>20}{A.number(tokens / n):>16}")
    return out


if __name__ == "__main__":
    print("\n".join(lines(A.Run())))
