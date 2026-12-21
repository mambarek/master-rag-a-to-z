# Exercise 5.1

The twelve questions of the kind "similar" come from the chapters Leave, Work, Office, Travel and IT. How does the
assistant do with questions that you write yourself?

1. Write four questions about the chapters Learning (`handbook/learning.md`) or IT (`handbook/it.md`). The topic
   should be in the handbook, the answer not. Example: "How long does the mentoring last for interns?" The handbook
   covers mentoring only for new colleagues.
2. Append them to `test_set.jsonl`, with `"sources": []`, `"keywords": []` and `"kind": "similar"`. As the reference
   answer you write "That is not in the handbook." and one sentence on what the handbook covers instead.
3. Run `measure.py` again and read the cases with `show.py`.
4. For which of your questions does the old way invent something, for which the new one? And where does the evidence
   show the mistake?

Tip: Good questions of this kind change exactly one detail of something the handbook covers: another person, another
place, another device. If you want to see a result faster, first check the questions one by one with
`uv run python assistant.py "your question"`.

The solution is in [solution.md](solution.md). Try it yourself first.
