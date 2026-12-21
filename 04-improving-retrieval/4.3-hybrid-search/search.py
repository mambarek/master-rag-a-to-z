"""Shows the three best chunks, dense and hybrid: uv run python search.py "question" """
import sys

from hybrid import Search, ranking, weighted
from index import connect

WIDTH = 46  # side by side: fits into the terminal


def short(provenance):
    """Only the section, the chapter would make the line too long."""
    return provenance.split(" › ")[-1][:WIDTH - 2]


def main():
    from sentence_transformers import SentenceTransformer

    question = sys.argv[1]
    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    dense, keywords = search.dense(question), search.keywords(question)
    left, right = ranking(dense)[:3], weighted(dense, keywords)[:3]
    print(f"{'':3}{'dense':{WIDTH}}hybrid")
    for rank, (a, b) in enumerate(zip(left, right), 1):
        a, b = search.chunks[a], search.chunks[b]
        print(f"{rank:<3}{a.source + ' › ' + short(a.provenance):{WIDTH}}"
              f"{b.source + ' › ' + short(b.provenance)}")


if __name__ == "__main__":
    main()
