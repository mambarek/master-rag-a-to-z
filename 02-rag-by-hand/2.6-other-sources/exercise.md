# Exercise 2.6

`without_duplicates` only finds texts that are the same word for word. But the meal
allowance appears three times with different text: in the PDF as a flattened table, in
the Word file and in the API as sentences with column names. The same content, three
sections.

Write `nearly_equal(a, b, threshold)`: it compares two texts with
`difflib.SequenceMatcher` from the standard library (upper and lower case do not count,
`ratio()` returns a value from 0 to 1). Also write `near_duplicates(sections, threshold)`:
it returns all pairs whose similarity reaches the threshold, the most similar first.

Try them on `load_all` from `sources.py` with the thresholds 0.9, 0.85 and 0.7. Which
pairs does it find each time, and which of them really are the same content? Which
threshold would you choose, and which of the three meal allowance versions would you
keep?

The sample solution is in [solution.md](solution.md). Try it yourself first.
