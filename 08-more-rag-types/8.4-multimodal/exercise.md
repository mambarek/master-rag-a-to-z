# Exercise 8.4

In the video every way had its strength: the text search over the transcripts (W2) knows the wording, the search in
the page images (W3) sees tables and charts. Studies say: text and image together often find the most. Try it on our
pages. You mix the page orders of W2 and W3 with Reciprocal Rank Fusion, `rrf` from 4.3.

Preparation:
1. Qdrant is running (`docker compose up -d`), your `.env` contains `PAGE_MODEL` from `.env.example`, and Tesseract
   is installed (see README). For the search you need Ollama only for the check in `read`.
2. Run once in the folder of this lesson. The transcripts come from `transcripts.json` in the repository:
   ```bash
   uv run --extra multimodal python multimodal.py read
   uv run --extra multimodal python multimodal.py index
   ```
3. Look at what the ways deliver as the first three pages today:
   ```bash
   uv run --extra multimodal python multimodal.py search "How much may a hotel in Copenhagen cost per night?"
   ```

Tasks:
1. Write a function `mix(text_pages, image_pages, k=60)` in `multimodal.py`. Both arguments are lists of pages like
   `"b2_table.png"`, the best first. It returns the mixed list, the best first. Compute with the formula from 4.3:
   every page gets 1 divided by (k plus its rank) from every list, rank 1 is the first. If it is missing in a list,
   it gets nothing from there. That happens: the text search also knows pages that are missing in W3, for example
   `purchasing.png`, which is in quarantine. Look at `rrf` in `hybrid.py`. Why can't you call it directly here? A
   dictionary from page to points is enough.
2. Add a line `w2+w3` to `command_search`. The page order of W2 comes from `page_order` (from the ten candidates of
   the reranker), the one of W3 from `search_pages` with `count=12`. Try three questions: the one about the hotel
   in Copenhagen, "How many tickets did the help desk have in March 2026?" and "How many days of annual leave do I
   get?".
3. Measure the mix. For that you need the page orders of all questions from the measurement in the video. They are
   in `page_orders.jsonl`, so you save yourself a run of about 12 minutes. Every line is one question:
   `id`, `kind` (`image` for the 16 image questions, otherwise the kind of the case from 7.5), `role`, `correct`
   (the correct pages) and `order` with the page orders of `w2` and `w3`, just as the measurement got them in the
   role of the question. With `measures` from `measure.py`, compute Hit@1, Hit@3 and MRR@3 for `w2`, `w3` and
   `w2+w3`, separately for the image questions and the 104 cases. MRR@3 is the mean of the third value that
   `measures` returns. Then compute once more, only with the questions whose correct page appears in the order of
   `w3`.
4. Questions to think about:
   - For which questions does the mix win, for which does it lose against the better of the two ways? Read the
     cases, not only the means.
   - `purchasing.png` is in quarantine (the notice of the supplier from 5.3, read by the OCR, part 3). What does
     that mean for questions about purchasing, in W3 and in the mix?
   - `k=60` comes from the text search with long lists. We mix at most twelve pages. What does a smaller `k`
     change, for example 5?

Tip: `enumerate(items, 1)` counts from 1, so you have the rank right away. And `sorted(points, key=points.get,
reverse=True)` orders the keys of a dictionary by their values, the largest first.

The sample solution is in [solution.md](solution.md). Try it yourself first.
