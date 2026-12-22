# Solution 10.1

The cases do not have the one right answer. What matters is which question of the decision guide tips the balance
and what you measure before you commit.

## 1. Five cases

| Case | decides | take | measure |
|---|---|---|---|
| Operating manuals, many devices and versions | Question 3: a lot of knowledge, many similar sections | RAG with an index, filter by device and version before the search (like the permissions in 5.2) | test questions per version: does the answer come from the right one? |
| Summarising customer letters in the company's tone | Question 0: the letter is in the prompt, no knowledge is missing | no RAG at all; behaviour with rules and examples in the prompt, fine-tuning only if that is not enough | form and tone on sample letters |
| This week's canteen menu | Question 3: one page, everyone may see everything, it changes once a week | everything in the prompt, with a cache; rebuild the prompt every Monday | a few test questions every week |
| Error codes in logs that grow every hour | Special case exact words and fast-changing data | keyword search at run time over the logs (as in 7.5), no index that lags behind | does the search find the code, and how fast |
| Creating a ticket and assigning it to a department | Question 2: the steps are fixed | fixed flow: the model fills in the fields and chooses the department from a fixed list, the code asks back when fields are missing and creates the ticket; no agent | right department on test cases, share of questions back |

## 2. The calculation with £10 a day

With the assumptions from the video (1,000 questions, 16 answer tokens, £1 and £5 per million tokens, cache a
tenth), documents `times` as large as ours cost per day in pounds (24 tokens are the question, 80 turn the 16 answer
tokens at five times the price into prompt tokens):
- without a cache: (times × 2,295 + 24 + 80) / 1,000, so over £10 from documents **5 times** as large (£11.58,
  about 16 pages);
- with a cache: (times × 229.5 + 24 + 80) / 1,000, so over £10 from documents **44 times** as large (£10.20, about
  138 pages). That is then about 101,000 tokens per question: too much for our local model, but not for many
  windows in the cloud;
- RAG stays at about £0.36 a day, however large the documents are; with the checking step from 7.4 at £0.80 (661
  prompt tokens over all calls, plus 12 answer tokens of the checking steps).

To check, set `SIZES = (1, 4, 5, 43, 44, 100)` and start `reading.py --cost`. So the cache moves the limit far
back, but it does not lift it: every question reads all of the documents.

## 3. The measurement

Our values from the first run (the second differed by at most 4 %, except reading with the cache at 8,192 tokens:
0.15 s instead of 0.24 s):

| Window | Tokens | Read cold | per 1,000 tokens | with cache | ms/token | Memory |
|---|---|---|---|---|---|---|
| 4,096 | 3,016 | 6.6 s | 2.20 s | 0.11 s | 24.1 | 5.1 GB |
| 8,192 | 6,670 | 16.7 s | 2.50 s | 0.24 s | 26.6 | 5.8 GB |
| 16,384 | 12,897 | 38.2 s | 2.96 s | 0.20 s | 27.4 | 7.0 GB |
| 32,768 | 25,640 | 100.8 s | 3.93 s | 0.33 s | 36.2 | 9.5 GB |

- **Reading:** per 1,000 tokens it takes longer from stage to stage, 2.20 → 2.50 → 2.96 → 3.93 s. So reading grows
  faster than the length, because every token looks at all tokens before it. At 25,640 tokens you wait 100.8
  seconds for the first word.
- **Writing:** even with the beginning from the cache it gets slower, 24.1 → 36.2 ms per token. Every new token also
  looks at all tokens before it.
- **Memory:** 5.1 → 9.5 GB, so 4.4 GB for 28,672 tokens more, about 150 KiB per token. That fits the
  about 144 KiB from 2.5 (the GB values are rounded). Up to 14,000 tokens, 7.0 GB are enough.

Your numbers will look different, the direction should be the same. If you compare, write down the same as we did:

**Measurement record:** Apple M1 Max with 64 GB, macOS 27.2.1; Ollama v0.40.21 with qwen3:8b; flash attention on;
cache for keys and values in f16; Ollama started with `OLLAMA_CONTEXT_LENGTH=4096`, every request sets the window
itself (`num_ctx`). Two runs, the second in descending order, in 5 minutes 44 seconds; meanwhile no other model was
computing.
