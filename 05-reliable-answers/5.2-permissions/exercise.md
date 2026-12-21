# Exercise 5.2

The leak test checks that nothing forbidden shows up. Whether the right people still find what they need, it does
not check. We did this counter-check by hand in the video, with a single question. Make it automatic.

1. Write `counter_check.py`. For the sensitive questions from `leak_test.py`, fix which section in
   `handbook/hr.md` answers them. The chapter does not answer two of the eight questions; leave those out.
2. Search as the role "hr" and check for every question: is the right section among the three sources?
3. Also check that the role "everyone" loses nothing: Hit@1 on the answerable questions from `test_set.jsonl`, once
   without a filter and once with the role "everyone".
4. Like `leak_test.py`, let the script end with `SystemExit` if one of the two checks fails.
5. A filter that blocks everything passes every leak test. Why does it fail your counter-check? Try it out: give HR,
   as a test, only the rights of the role "everyone".

Tip: The function `leaks` in `leak_test.py` shows how you get the three sources. For Hit@1 only the first counts. A
chunk `c` matches a source from the test set if `f"{c.source}#{c.sections[0]}"` is in its list `sources`, as in 4.3
and 4.4.

The solution is in [solution.md](solution.md). Try it yourself first.
