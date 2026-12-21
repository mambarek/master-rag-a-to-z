# Solution 6.7

Our state: as at the end of part 5, so the corrected test set and `assistant.py` from the repository, without the
change from part 6. Measured with qwen3:8b through Ollama, as in the video. With the same state we got the same 86
answers word for word three times on one day (21 December 2026). With another model or another version your numbers
look different; the way of working stays the same.

## Task 1: The table

```
Layer       Kind                        Cases  Numbers in the test set
Search      pushed back by reranker         1  51
Search      cut off by K                    1  64
Search      not a candidate                 1  69
Model       left out                        4  5, 7, 63, 72
Model       missing entirely                2  15, 67
Model       overlooked                      1  68
Model       answers anyway                  1  83
passed                                     75  1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13, 1…
Hints on the measurement in 6 cases, one by one: debugging.py <number>
```

75 of 86 pass. Of the eleven that fail, three get stuck in the search, each in a different way, and eight at the
model. Read in the video were 7, 63, 68, 69 and 83, and in part 6 the other questions that flip, and 64. We take 5, 51
and 67: three different kinds of error. In the video they only appear in the tables, with layer and kind; here you
read whether the tool's verdict is right.

## Tasks 2 and 3: Three cases

### Question 5: Form F-22

```
Question: What is form F-22 for?
· Measurement  “head of department” is in the evidence, not in the answer
✓ Data         index up to date, source allowed, keywords are in the section
✓ Chunks       every keyword in one chunk (1 chunk in the section)
✓ Search       place 1 of 3 (dense 1, keywords 1, mix 1)
✓ Prompt       source as [1], 307 of 4096 tokens
✗ Model        read, left out when writing: “head of department”
✓ Check        lets it through: all evidence is there word for word
→ first error: Model (left out)
```

**Reading.** The answer: "Form F-22 is needed for orders above £500. [1]". In the handbook, under "Orders", it says:
"Your team lead approves other orders up to £500; above that you need form F-22 and the approval of your head of
department." The model copied the second half of that sentence as its evidence: "Above that you need form F-22 and the
approval of your head of department." For the answer it kept the form and the amount, but not the approval. That is
exactly what the hint on the measurement says: the keyword is in the evidence, not in the answer.

**First error: Model, left out** (failure point 7, incomplete). Search and prompt are fine: the source is in the prompt
as [1], in first place.

**Is the test too strict?** No. Above £500 the form alone is not enough; you also need the approval.

### Question 51: Wedding and evening class

```
Question: How many days off do I get for my wedding and for an evening class at the l…
· Measurement  “two days” is in the evidence, not in the answer
✓ Data         index up to date, source allowed, keywords are in the section
✓ Chunks       every keyword in one chunk (2 chunks in the section)
✗ Search       the reranker pushes it from place 2 to 4, 3 go into the prompt
· Search       ahead: leave.md#Annual Leave, leave.md#Requesting Leave
✗ Prompt       the source is not in the prompt
· Model        not rated: the source was not in the prompt
✓ Check        nothing to check: the model says “not there”
→ first error: Search (pushed back by reranker)
```

**Reading.** The question needs two sources, "Special Leave" and "Training Leave". With two sources, the search shows
the weaker one, here "Training Leave": in the mix it was second, and the reranker pushes it to place 4, behind "Annual
Leave" and "Requesting Leave". Those are about days off as well, but not about these two occasions. Only three chunks
go into the prompt, so the model sees the wedding, but not the evening class. Its evidence: "For your own wedding it is
two days." and "For moving house you get one day of special leave.", both word for word from "Special Leave". Then it
says in_handbook false, and you see "That is not in the handbook." The hint on the measurement points to the model
("two days" is in the evidence, not in the answer), but the first error lies before it.

**First error: Search, pushed back by the reranker** (failure point 2, missed the top-ranked documents). The source is
in the handbook, in one chunk and among the ten candidates; only the reranker puts it behind two other sections.

**Is the model to blame?** No. Our rule says in_handbook is true only if the evidence covers exactly the thing asked
about, and with one of the two sources the evening class is not covered. **Is the test too strict?** No: both were
asked.

### Question 67: Phone on the train

```
Question: Left my phone on the train
✓ Measurement  nothing unusual
✓ Data         index up to date, source allowed, keywords are in the section
✓ Chunks       every keyword in one chunk (1 chunk in the section)
✓ Search       place 1 of 3 (dense 1, no shared word, mix 1)
✓ Prompt       source as [1], 280 of 4096 tokens
✗ Model        neither in the evidence nor in the answer: “199”
✓ Check        lets it through: all evidence is there word for word
→ first error: Model (missing entirely)
```

**Reading.** The answer: "If you left your phone on the train, you should report the loss to IT immediately, even at
the weekend [1]." In the handbook, under "Lost Devices", it says: "Report a loss to IT immediately, even at the weekend.
IT locks the device remotely. The IT emergency number is internal extension 199." The model took only the first
sentence as its evidence. The emergency number is in neither the evidence nor the answer.

**First error: Model, missing entirely** (failure point 7, incomplete). The search is fine: place 1, although question
and section do not share a single word; the dense search finds the meaning.

**Is the test too strict?** No. "Report it to IT immediately, even at the weekend" helps little without the number you
call.

## Task 4: Changes for a whole group

| Question | first error | change for the group |
|---|---|---|
| 5 Form F-22 | Model, left out | a rule for the answer: take over all details from the evidence (part 6) |
| 51 Wedding and evening class | Search, pushed back by the reranker | for questions with two topics, more room in the prompt: a larger K (the prompt has room, at most 322 of 4,096 tokens, but more chunks also bring more distractors, 4.12); or one search for each part of the question |
| 67 Phone on the train | Model, missing entirely | a rule for the evidence: all sentences that belong to the question; plus the rule for the answer from part 6 |

What the rule from part 6 does in these three cases is in the saved runs:
- **5:** nothing. The head of department is still missing; the answer only gets a little longer: "Form F-22 is needed
  for orders above £500 in the purchasing process. [1]"
- **51:** unchanged, the same evidence and again "That is not in the handbook." A rule for the answer does not bring a
  source into the prompt.
- **67:** The evidence now holds all three sentences of the section, with the emergency number. The answer adds "IT will
  lock the device remotely.", but 199 is still missing. So the case moves from "missing entirely" to "left out", into
  the very group the rule is meant for, and still fails.

## Task 5: Measured

Besides the rule from part 6, we tried two more lines in `RULES`, each on its own, each a whole run:

| changed line | passed | better / worse |
|---|---|---|
| none (state after part 5) | 75 of 86 | – |
| `answer:` "… with all details from the evidence and the source number like [1]." (part 6) | 72 | 2 / 5 |
| `answer:` "short, from the evidence, without leaving out any detail from it, with the source number like [1]." | 75 | 5 / 5 |
| `evidence:` "… that answer the question, word for word, without a source number." | 70 | 1 / 6 |

The line from part 6 costs three passes. The second line wants the same and gets further: it reaches four of the six
cases in which the model left something out or missed it entirely (5, 63, 67 and 72, so two of our three cases), and
it turns the answer about the café (83) into "That is not in the handbook." The sum still stays at 75, because five
other answers lose a detail or turn into refusals (27, 30, 50, 58, 60). The third line only touches the evidence and
costs the most. In our runs no piece of evidence ever carried a source number, so there was nothing to repair; still
five answers lose a detail (20, 27, 58, 59, 60), and 86 gets an answer although the handbook does not cover it. Only
67 gets better. Every line in `RULES` moves questions in both directions; which ones, you only see question by
question. The changes from task 4 for questions 51 and 67 we have not measured; try them out.

## Task 6: To think about

For the rule from part 6: two questions get better. 63 now names the £300 from its evidence, and 83, the café, now
says "That is not in the handbook." instead of an answer about working from home. Five get worse. Two right answers
turn into refusals: in 38 the model writes the quotation marks around "Report phishing" as single instead of double
ones, so its evidence is no longer word for word and the check rejects the answer; in 50 it copies both right
sentences as evidence and still says in_handbook false. Three questions without a source lose their right refusal: 54
now says in its own words that the handbook does not mention more leave, with a source number [2], so neither the test
nor the answer cache takes it for a refusal; 80 answers the question about the Railcard with "Standard class rail
travel is reimbursed in full. [1]"; and 86 answers the question about the number of guests with the rule that guests
must be accompanied. On top of that, question 64, which failed before already, now gets an answer about the VPN
instead of "That is not in the handbook." That counts as "same" in `--compare`; you only see it by reading.

The price: 15 % more tokens in the answer, 69.7 instead of 60.5 on average, and six more in the prompt. The refusals
drop from 20 to 19, but at the wrong places: three new ones (38, 50 and 83, only the café is right), and four are gone
(54, 80 and 86, which the handbook does not cover, and the honest one of question 64, whose source did not reach the
prompt). 62 instead of 61 answers may go into the answer cache from 6.6, because it never saves refusals. One more
sounds good, but the four that come in are 54, 64, 80 and 86, and the right answers to 38 and 50 drop out. A changed
`RULES` also makes all old entries in the cache invalid (6.5). The time per question rose in both pairs, from 1.82 to
2.16 and from 1.82 to 2.03 seconds. That fits the longer answers: in our runs every answer token took about 0.02
seconds, so nine more are about 0.2 seconds per question. Two equal runs with the rule were 0.13 seconds apart.

Keep it? No. The rule hits its group only once (63), loses two right answers, and gives four questions a wrong or
disguised answer that would even go into the cache. Often you have to weigh a wrong answer against a refusal; here the
rule brings more of both. We keep the old line in `RULES`. Two to five on the same 86 questions on which we looked for
the cause does not prove that the rule harms everywhere; but nothing here speaks for it.
