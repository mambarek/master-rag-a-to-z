# Solution to exercise 2.6

The code is in [solution.py](solution.py). Usage in this folder: `uv run solution.py`.

```python
def similarity(a, b):
    """0 to 1: how much of the two texts matches; upper and lower case do not count."""
    # autojunk=False: otherwise SequenceMatcher skips frequent characters in long texts
    return SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


def nearly_equal(a, b, threshold):
    return similarity(a, b) >= threshold


def near_duplicates(sections, threshold):
    """All pairs at or above the threshold as (similarity, a, b), most similar first."""
    pairs = [(similarity(a.text, b.text), a, b)
             for a, b in itertools.combinations(sections, 2)]
    return sorted((p for p in pairs if p[0] >= threshold), key=lambda p: -p[0])
```

`itertools.combinations` forms every pair exactly once. With 46 sections that is 1,035
comparisons, which is quick. With tens of thousands of sections the number of pairs
grows with the square; then you use methods that only compare similar candidates, such as
MinHash.

The result:

```
Threshold 0.9:
   1.00  Rail and Air (handbook.pdf) · Rail and Air (travel.html)
   1.00  Hotel (handbook.pdf) · Hotel (travel.html)
Threshold 0.85:
   … the same two, plus
   0.87  Meals (handbook.pdf) · Meals (travel-expenses.docx)
Threshold 0.7:
   … the same three, plus
   0.72  Form F-24 (northwind.db) · Form F-31 (northwind.db)
```

- **0.9** finds only what `without_duplicates` finds as well.
- **0.85** finds the meal allowance: the same content, once as a flattened table, once as
  sentences.
- **0.7** is too low. F-24 and F-31 are two different forms. Their sentences are only
  built from the same template and are therefore similar.

The third meal allowance, from the API, is found by none of the three thresholds: its
similarity to the Word file is 0.56, to the PDF 0.37. It has only the table, without the
sentences before and after it, and different column names ("Allowance in GBP: 14"
instead of "Allowance: £14"). A comparison of characters does not find something like
that. For that you compare the meaning, for example with embeddings.

So 0.85 fits here. Always check a threshold on real pairs from your own data, as here:
read the pairs just above and just below the threshold.

And be careful: nearly equal does not mean the same content. If you write "five hours"
instead of "four hours" in "Rail and Air", the similarity is 0.95. But the rule is a
different one. If you deleted everything from 0.85 on, one of the two rules would simply
be gone, and you would not know which one applies. These are exactly the pairs you want to
see, not delete.

And which meal allowance should you keep? `without_duplicates` keeps the newer version.
Here that would be the PDF (1 March) and not the Word file (1 February). But the PDF has
lost its table: "Absence Allowance more than eight hours £14 full day £28". The Word
version writes the same values with column names. With the same content, the more
readable version is the better choice. With different content, the newer one still
applies. The API is as new as the PDF and has column names, but only the table. It does
not have the sentence that the allowance is reduced when a meal is included in the hotel
price. So I would not keep it on its own.
That is why we would rather look at a nearly equal pair once than delete it blindly.

A word on `autojunk=False`: from 200 characters on, `SequenceMatcher` otherwise skips
characters that occur very often, such as spaces and "e". For our sections this changes
nothing; for long texts the similarity can come out clearly too low.
