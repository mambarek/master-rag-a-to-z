# Exercise 4.2

In the video we measured structure-aware chunking with at most 300 characters per chunk. Is that a good limit?

Measure structure-aware chunking with different maximum lengths: 100, 150, 200, 300 and 500 characters, plus whole
sections without any splitting. Print Hit@3, MRR and the hit rate of the everyday questions for every variant.
Which length finds best? And what does the language model get to read then?

Tip: You don't have to copy `compare.py`. Import the module and replace the list `VARIANTS` before you call
`main()`. You get whole sections with a very large limit, for example `10_000`.

The solution is in [solution.md](solution.md). Try it yourself first.
