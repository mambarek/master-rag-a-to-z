# Solution 9.1

Measured on 22 December 2026 with `qwen3:8b` through Ollama, bge-m3 and the reranker from 4.4, role `everyone`.
`search` measures only part A: at which place among the ten reordered chunks is the first right one? That needs no
model, and the result is the same in every run. Your numbers can differ a little if you have other models or versions.

| Version | Hit@1 | Hit@3 | MRR | missing |
|---|---|---|---|---|
| Starting point (as in the video) | 0.905 | 0.952 | 0.934 | 1 |
| 1: without `similarity_top_k` in the fusion | 0.893 | 0.917 | 0.905 | 7 |
| 2: `mode="simple"` | 0.893 | 0.940 | 0.920 | 3 |
| 3: without the four lines in `node` | 0.917 | 0.952 | 0.938 | 2 |
| 4: `num_queries=4` (for comparison) | 0.905 | 0.952 | 0.935 | 0 |

84 questions: one question makes 0.012. Only task 1 makes the averages clearly worse: MRR 0.905 instead of 0.934, and
seven questions are missing instead of one. Tasks 2 to 4 move the averages by at most 0.014. What really changes only
shows when you look at the single questions.

## 1. top-k of the fusion
Without `similarity_top_k` the default 2 applies: the fusion passes on only two chunks. The reranker orders these
two, and the prompt never gets three chunks, only two at most. So Hit@3 in this row really means Hit@2.

The single questions show what that costs:
- **Six questions lose** the right chunk completely. Three of them were at place 1 before: q015 (what form F-24 is
  for), q058 (how early to ask for two weeks off) and q094 (how early to announce visitors to a meeting). The fusion
  had the right chunk there only at place 3 or later; with ten candidates the reranker brought it to the front, with
  two it never gets to see it. Then q064 (WhatsApp on the work laptop, place 5), q090 (flexi days, place 8) and q087
  (commuter benefit, place 9).
- **Two questions gain**, both from place 2 to 1: q057 ("I've lost my pass for the door, what now?") and q088 ("Do I
  get anything towards my monthly pass?"). There the fusion has the right chunk among its first two, but among ten
  candidates the reranker puts another one before it. If it only gets two, it can no longer do that.

That also means: the reranker is not infallible. In these two questions, with other words than in the handbook ("pass
for the door" instead of access card, "monthly pass" instead of season ticket), it is wrong where the fusion is right.

You notice this through no error message. For the six questions the right chunk never reaches the prompt, so the best
they can still get is the answer "That is not in the handbook." And for questions that need two sections, the third
chunk is missing from the prompt.

## 2. Mixing without rescaling
The scores of the two lists are in quite different ranges. For "How many days of annual leave do I get?", the first
five of 42 allowed chunks:
- dense search: 0.74 0.68 0.62 0.60 0.59 (cosine similarity; all 42 between 0.29 and 0.74)
- BM25: 3.34 2.74 2.60 2.04 1.53 (no fixed upper limit; 20 of 42 chunks have 0)

`simple` takes the highest score of each chunk from both lists, without rescaling and without weights. The weights 0.9
to 0.1 no longer play a part. Ten chunks have a BM25 score above 0.74, the best cosine similarity. With `simple`,
exactly these ten are the candidates for the reranker, in the order of BM25; for this question the dense search no
longer decides anything.

Over all 84 questions, little changes: one question gains (q090, flexi days, place 8 → 6), two lose their chunk
completely: q072 ("Can I get a Python book paid for?", before at place 1) and q064 (WhatsApp, place 5). In the
bootstrap from 4.5 the difference in MRR lies between -0.040 and +0.001, so a sure loss it is not, but only just. Why
so little? The reranker orders the ten candidates itself; it sees which ten chunks arrive, not in which order. Behind
a reranker, what counts in the fusion is above all which chunks get into the first ten, and that is exactly what q072
and q064 miss. Without a reranker it would be different: then the fusion decides directly which three chunks are in
the prompt.

## 3. Metadata in the text
Without the four lines, LlamaIndex puts all metadata with their names in front of the text, separated by an empty
line:

```text
provenance: Working Time and Place of Work › Flexitime
source: work.md
access: everyone

Core hours are between 10:00 and 15:00. Before and after that you plan your working day freely. …
```

With the four lines, exactly our embedding text from 4.1 stands there: the provenance line and below it the text.
Without them, every chunk also has the words `provenance`, `source` and `access`, the role and the file name. That
changes the vectors, the words for BM25, the text for the reranker and the prompt.

And the search hardly changes: four questions move up a little, two move down. q057 and q088 go from place 2 to 1,
q087 and q090 one place up; q089 goes from place 1 to 2, and q064 (WhatsApp, place 5) is no longer among the first
ten. In the bootstrap from 4.5 the difference in MRR lies between -0.016 and +0.025: no sure gain and no sure loss.
The four questions that gain each use a word that does not occur in the handbook: door, commuter, monthly, flexi.
Three of them are about `office.md`. An obvious guess is that the file name gives the chunk a hint about its topic.
Whether it really is the file name, this measurement does not show. For that you would leave only `source` in the
text and measure again.

Does that mean: leave out the four lines? Not for the comparison in this lesson, because there LlamaIndex should
embed exactly our text. For your project it is a hint that what stands around a chunk changes how well it is found.
But then on purpose: with the file name, not with `access: everyone` in every chunk, and measured.

Important: after putting it back, run `uv run python with_llamaindex.py index` once more. Otherwise the dense search
keeps searching the vectors of the changed texts. The guard `check_collection` does not notice, because it only
counts the chunks.

## 4. Extra calls
With `num_queries=4` the recorder shows two requests instead of one:

```text
  POST /v1/chat/completions  temperature 0.0  reasoning_effort none  65 prompt tokens  0.9 s
  POST /v1/chat/completions  temperature 0.0  reasoning_effort none  280 prompt tokens  1.5 s
```

The first one is new. LlamaIndex asks the model to write three more search queries for your question, one per line:

```text
You are a helpful assistant that generates multiple search queries based on a single input query. Generate 3 search
queries, one on each line, related to the following input query:
Query: How many days of annual leave do I get?
Queries:
```

(In the prompt, the first two lines are one.)

Not a word about our handbook or our company: the model does not know what the queries will search. The answer is
split at the line breaks, and then the fusion searches with all four questions, so four times in each list. The three
new queries are not in the recorder, but in the answer of the model. I printed them as well; written by the model:

```text
How many annual leave days am I entitled to?
What is the standard annual leave entitlement for employees?
How is annual leave calculated based on years of service?
```

The model does not know our handbook and adds what was not in the question: a "standard" entitlement, and leave
"based on years of service". In our handbook all employees have 30 days, and nothing depends on years of service. So
the queries ask about general knowledge, not about our handbook. With other questions it is even clearer: for "When
are core hours?" the model wrote "When are core hours at universities?" and "What are the typical core hours for
students?".

That costs one more call per question, in the recorder between 0.6 and 1.6 seconds. Measurement A takes 105 seconds
with `num_queries=4` instead of about 11. For the search it brings one question back into the first ten: q069
("What's the latest I can get to the office?"), missing before, is now at place 7 (row 4 of the table). All other
questions keep their place.

## On the questions to think about
- Task 1 costs the most: six questions lose their right chunk, three of them were at place 1, and the prompt gets at
  most two chunks. Here you see it in the averages too (MRR 0.905 instead of 0.934, seven missing instead of one), but
  two other questions gain, and the bootstrap still reaches from -0.076 to +0.010. Task 2 costs two questions, task 3
  moves a few places back and forth. Guessing beforehand is hard: I would have bet on task 3, and here it hardly
  changes anything. None of the values reports itself with an error. So: look at the single questions.
- Multi-query is worth it when questions are short or unclear, or when the handbook uses other words than the people
  asking. Then a second wording finds what the first one misses. For that, every question waits for one more call.
  For our questions it hardly paid off: one more question among the first ten, at place 7, for one more call per
  question and almost ten times as long for measurement A. If you try it, then with a prompt of your own that says
  what the handbook is about.
- In the answer you are most likely to notice task 1 (for six questions the right chunk is missing from the prompt)
  and task 4 (the waiting time). Tasks 2 and 3 mostly shift places; you only see that in the measurement.
