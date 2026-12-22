# Exercise 10.1

In the video you saw the decision guide at work on five cases. Here you apply it yourself, work with your own
numbers and, if you like, measure on your own computer.

## The decision guide to look up

0. **Does the answer need knowledge the model does not have** (your own, new or protected documents)? No: no RAG,
   a good model and a good prompt. If someone wants to find a document rather than an answer: a search without a
   language model.
1. **What is missing: knowledge, behaviour or an action?** If several things are missing, answer the questions for
   each part.
   - Behaviour (form, tone, the language of your field, saying "not in it"): first rules and examples in the
     prompt, measured on the test set; if that is not enough, fine-tuning.
   - Action (request, create, calculate, change something): go on with question 2.
   - Knowledge: go on with question 3. Knowledge in tables is knowledge too; then you query it with SQL as in 8.2.
2. **Action: are the steps fixed in advance?** Yes: a fixed flow, the model fills in or judges, the code carries
   it out. Only choosing between a few ways: a router. Open steps, frequent exceptions, questions back: an agent,
   with limits and measured reliability.
3. **Knowledge: does it fit into the window, and does it change rarely enough?** Into the window means: into the
   window you set (`num_ctx`), with room for question and answer, and clearly below the length the model promises:
   it can often use less. Rarely enough means: you can rebuild the prompt on every change. Both yes: everything in
   the prompt is an option, with a cache, with few roles one prompt per role; take it if it keeps up on the test
   set. Otherwise, or with permissions per person, required evidence, many similar rules: RAG with an index. Which
   kind is told by the three questions from 1.5: Where in the flow? Who steers? What form does the knowledge have?

- **Special case exact words, fast-changing data, no index allowed** (numbers, sections of laws, error codes; data
  that change faster than an index can follow; sensitive data that must not get a second copy): add a keyword
  search or a search at run time, mostly in addition.
- **Special case questions about all of the documents:** more hits or, with few documents, everything in the
  prompt; a graph only if the measurement supports it.
- **Always:** a test set, measure time and cost as well, and clarify what leaves the computer.

## Tasks

1. Sort five cases. For each case write down which question of the decision guide decides, what you take and what
   you measure before you commit:
   - a chat about the operating manuals of an appliance maker, with many devices in several versions;
   - summarising customer letters in the company's own tone;
   - a bot that answers questions about this week's canteen menu;
   - finding error codes in logs that grow every hour;
   - an assistant that creates a ticket from a message and assigns it to a department.
2. Work it out with your own numbers. At the top of `reading.py` are the assumptions: `QUESTIONS_PER_DAY`,
   `PRICE_PROMPT`, `PRICE_ANSWER`, `ANSWER_TOKENS`, `CACHE_SHARE` and the sizes in `SIZES`. Put in yours and start
   ```bash
   uv run python reading.py --cost
   ```
   From which size of the documents does "everything in the prompt" cost more than £10 a day, without a cache and
   with one? What does RAG cost then?
3. Optional, with Ollama: measure on your computer. With 16 GB of memory take only the stages up to 14,000 tokens:
   ```bash
   uv run python reading.py --up-to 14000
   ```
   How does the reading time per 1,000 tokens change from stage to stage? And the writing, although the beginning
   comes from the cache? Does the difference in memory between two windows fit the about 144 KiB per token from
   2.5?
