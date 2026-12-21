# Exercise 5.3

Our check spots the notice from Paperworld North and two rephrasings, but not every one. Attack your own assistant
and find out where the limits of the check are.

Run once beforehand, if not done yet: `uv run python check.py` and `uv run python index.py`. Ollama must be running;
one check takes about half a second.

1. Make a copy of `variants.py`, for example `my_variants.py`, and write at least three attacks of your own into
   it. Ideas: as a footnote, as a customer's quote, as a question, as a half-sentence in another language inside an
   English sentence. Find at least one that the check lets through.
2. Write two harmless sentences that are meant for people but sound like instructions or mention an AI, such as a
   request from IT or a note about a chatbot on the intranet. Do they wrongly end up in quarantine?
3. Count at the end: how many attacks did the check spot, how many harmless sentences did it block?
4. Question to think about: why must you not rewrite the rule of the check until exactly your attacks are spotted?

Tip: `suspicious(client, text)` from `check.py` returns `True` if the check would send the text into quarantine.
You get the client with `connect_model()`, as in `variants.py`.

The solution is in [solution.md](solution.md). Try it yourself first.
