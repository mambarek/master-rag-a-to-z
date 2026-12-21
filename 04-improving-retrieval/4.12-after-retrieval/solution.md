# Solution 4.12

All runs with the eight laws and the 64 questions from 4.9, with the provisions from 4.10 ("structure 512") and with
bge-m3 for the questions and the sentences. The solution needs no language model. We count as
`after_retrieval.py condense` does: is the evidence sentence whole in one chunk of the context, and how many tokens
does the context have on average?

## The code

```
uv run python solution.py
```

- `with_neighbours(keep)` gets `True` or `False` per sentence and looks at a small window for every sentence: the
  sentence before, the sentence itself and the sentence after. If one of them is `True`, the sentence stays. Slicing
  takes care of the edges: `keep[max(i - 1, 0):i + 2]` stops at the end of the list by itself, and `max` prevents a
  negative index from counting from the back at the first sentence.
- `neighbour_filter()` works like `sentence_filter` in `after_retrieval.py`: the same parts from
  `parts_within_budget`, the same sentence vectors, the same threshold. Only `with_neighbours` decides which sentences
  stay, instead of the comparison alone. The header line stays at the front, a part without a sentence above the
  threshold drops out completely.
- `lines()` counts the evidence in the context and the tokens for four ways. The first three come unchanged from
  `Run.chunks`, so exactly from the conditions in the video.

## Result

```
Context (64 questions)   evidence in context  bge tokens avg
budget 2,100                              56           1,897
budget 1,100                              50             895
sentences ≥ 0.50                          51           1,222
with neighbour                            54           1,568
```

## Answers

**Does the filter with neighbours lose the evidence less often?** Yes. It has the evidence sentence in the context for
54 questions, the sentence filter alone for 51, the whole chunks for 56. The three questions that the neighbouring
sentence brings back all show the same reason: the evidence sentence lies just below the threshold, and a sentence
right next to it lies clearly above it.

- Line 21 ("For how many weeks can I get statutory sick pay?"): the evidence speaks of "28 times the weekly rate"; the
  word "weeks" of the question is not in it. Its similarity is 0.45. The sentences before and after it lie at 0.57
  and 0.61 and bring it along.
- Line 31 (basic award per year of work over 41): the evidence is the first item of a list, at 0.497, just below
  0.50. The sentence before it, which introduces the basic award, lies at 0.61.
- Line 62 (as a fixed-term employee, being told about permanent jobs): the evidence lies at 0.48, the sentence before
  it at 0.56.

**Where does it lie on tokens?** About in the middle. With neighbours the context has 1,568 tokens on average: 346
more than the sentence filter, but 329 fewer than the whole chunks, so about a sixth saved, and only 2 evidence
sentences lost instead of 5. For comparison the smaller budget: with 1,100 tokens 895 remain on average, but the
evidence is then missing for 14 questions instead of 8.

**What you take away:** For the search, a sentence is a small unit; for the meaning it is often too small. A sentence
just below the threshold gets lost although its neighbour clearly fits. The window of three sentences catches that
cheaply. But keep two things in mind: these are only three questions, and "evidence in context" does not yet say that
the answer gets better. Only the optional part with language model and judge measures that.
