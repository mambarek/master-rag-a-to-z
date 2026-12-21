# Exercise 4.11

The task runs in the lesson folder and needs neither Qdrant nor a language model: the HyDE passages are in
`rewrites.jsonl`, and the search is BM25.

## Task: Rewrite only when the search is unsure

In the video HyDE moved the keyword search forward for 24 questions and back for 17; on average we could not show a
gain. And every HyDE passage costs a call to the language model and several seconds. A cascade saves: first we search
without a rewrite. Only when the search is unsure do we rewrite the question and search again.

1. Build two rankings per question: "BM25" (without a rewrite) and "BM25 HyDE" (question and HyDE passage). Both ways
   are in `compare.WAYS`; the object `compare.Search()` reads the laws, the questions and the rewrites.
2. How do you recognise an unsure search? Take the highest BM25 score without a rewrite (`Search.words(question)`
   gives all the scores). If it is low, no chunk fits the question well.
3. Set the threshold so that a quarter, half and three quarters of the questions lie below it (`numpy.quantile`).
   Below the threshold you take the list with HyDE, otherwise the one without.
4. Evaluate every cascade with `compare.C10.evaluate()` and compare the MRR with `compare.C10.compare()`: against
   "no rewrite" and against "HyDE always". Count the calls to the language model.

How many calls do you need for the largest part of the gain? And do the unsure questions gain more than the sure ones?

Careful: we choose the threshold on the same 64 questions we measure on. The result is therefore rather too
favourable. In a project you choose the threshold on other questions and then check it on the test set.

The solution is in `solution.md`, the code in `solution.py`.
