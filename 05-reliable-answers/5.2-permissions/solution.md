# Solution 5.2

The chapter HR answers six of the eight sensitive questions:

| Question | Section in `hr.md` |
|---|---|
| When can I move up to a higher pay band? | Pay Bands |
| Which pay bands are there at Northwind? | Pay Bands |
| How long does a written warning stay in my personnel file? | Written Warnings |
| Can my team lead give me a written warning? | Written Warnings |
| How long is the probation period? | Probation |
| What notice period do I have after probation? | Notice Periods |

"How much do people earn at Northwind?" and "Does Northwind have a company pension?" are missing: the chapter names
the bands P1 to P5, but no amounts, and a company pension does not appear.

[solution.py](solution.py) checks both, HR and the role "everyone". It needs no language model, only Qdrant and a
collection filled with `index.py` from 5.2.

```
uv run python solution.py
```

My result (bge-m3, bge-reranker-v2-m3, about 30 seconds):

```
HR finds its section:                6 of 6
With forgotten rights, too strict:   0 of 6
Hit@1 on 69 questions: without filter 0.93, role everyone 0.94

Counter-check passed: whoever may, finds. Whoever may not, loses nothing.
```

What you learn from it:
- The leak test asks: does something forbidden show up? A filter that blocks everything never returns anything
  forbidden and therefore always passes it. The counter-check asks the other way round: does what is allowed
  arrive? That is where it fails.
- The second line shows this. If HR gets only the rights of the role "everyone" by mistake, it finds none of its six
  sections. The leak test would still be green.
- Hit@1 does not drop, it even rises from 0.93 to 0.94. None of the 69 answerable test questions needs the chapter
  HR, so the filter takes nothing away from ordinary employees. One question gains: for "Left my phone on the train"
  the section Written Warnings from `hr.md` lands in place 1 without the filter. With the filter the section Lost
  Devices moves up, the right one.
- Both checks belong together. With the leak test they form a gate that an automatic test run can execute before
  every change. That is what 6.3 is about.
