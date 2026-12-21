"""BM25: classic keyword search, built by hand."""
import math
import re
from collections import Counter

import numpy as np

# Not "it": in lower case that would also remove the IT department.
STOP_WORDS = set("""
a an the and or but if than then so as
i you he she we they me my mine your yours our us their them its
is are am was were be been being has have had do does did will would can could
must may might shall should
what which who whom where when why how
in on at of for to from with by about into over under up out per
not no only also too very just there here this that these those
s t m re ve ll d
""".split())


def words(text):
    """Lower case, without stop words; F-24 stays one word."""
    everything = re.findall(r"\w+(?:-\w+)*", text.lower())
    return [w for w in everything if w not in STOP_WORDS]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(words(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = np.mean(self.lengths)
        n_texts = len(texts)
        occurs = Counter(w for c in self.counts for w in c)  # in how many chunks?
        self.idf = {
            w: math.log(1 + (n_texts - n + 0.5) / (n + 0.5)) for w, n in occurs.items()
        }

    def scores(self, question):
        """One score per chunk: rare words count a lot, frequent ones little."""
        result = np.zeros(len(self.counts))
        for i, counts in enumerate(self.counts):
            norm = 1 - self.b + self.b * self.lengths[i] / self.average
            for w in words(question):
                tf = counts[w]
                if tf:
                    result[i] += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return result


if __name__ == "__main__":
    from document import load_chunks
    from index import embedding_text

    chunks = load_chunks()
    bm25 = BM25([embedding_text(c) for c in chunks])
    question = "What do I need form F-24 for?"
    print(f"Question: {question}\nWords:    {words(question)}\n")
    scores = bm25.scores(question)
    for i in np.argsort(-scores)[:3]:
        print(f"{scores[i]:5.2f}  {chunks[i].provenance}")
