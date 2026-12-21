# Exercise 4.1

Imagine the assistant already knew which file of the handbook holds the answer. How good would the search be then?

Write a script that searches every test question twice: once without a filter as in `measure.py`, and once only in
the file of the first correct source. Print Hit@3 and MRR for both runs, per kind and in total. For which kind does
the filter help most?

Tip: The file is the part of the ID before the `#`, for example `travel.md` in `travel.md#Rail and Air`. You can see
what a filter looks like in `search.py`.

The solution is in [solution.md](solution.md). Try it yourself first.
