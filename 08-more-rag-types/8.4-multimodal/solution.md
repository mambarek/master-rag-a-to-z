# Solution 8.4

Computed on 22 December 2026 with the page orders from run 1 of the measurement in the video (`page_orders.jsonl`). The
search computes without chance; runs 2 and 3 had the same orders.

## 1. The function `mix`

Below `rank_pages` in `multimodal.py`:

```python
def mix(text_pages, image_pages, k=60):
    """Exercise: Reciprocal Rank Fusion over pages. If a page is missing in a list, it gets
    nothing from there."""
    points = {}
    for pages in (text_pages, image_pages):
        for rank, page in enumerate(pages, 1):
            points[page] = points.get(page, 0) + 1 / (k + rank)
    return sorted(points, key=points.get, reverse=True)
```

What is in it:
- `points.get(page, 0)` returns the points a page has so far, 0 the first time. So every page gets into the
  dictionary, no matter in which list it comes first.
- `sorted(points, key=points.get, reverse=True)` goes over the keys, that is the pages, and orders them by their
  points, the most first.
- If two pages have the same points, their order from the dictionary stays: `sorted` is stable. The pages of the text
  search come first there. That becomes important in task 4.

Why not `rrf` from `hybrid.py`? Its first line is `total = np.zeros(len(rankings[0]))`. It assumes that every list
contains all numbers from 0 to n−1, as in 4.3: there both searches rank all chunks. Our lists have different lengths
and contain different pages. `rrf([0, 1], [2, 0, 1])` stops with an `IndexError`, because there is no place for the
number 2 in `total`.

## 2. The line `w2+w3` in `command_search`

The loop remembers the order of every way, W3 fetches twelve pages instead of three:

```python
    orders = {}
    for way, chunks in ways.items():
        search = Search(client, text_model, allowed, chunks=chunks, collection=COLLECTIONS[way])
        orders[way] = page_order(search.chunks, find_text(search, reranker, question))
        print(f"{way}: {', '.join(orders[way][:3])}")
    model = load_page_model(device())
    q = embed_questions(model, [question])[0]
    image = [f for f, _ in search_pages(client, q, allowed, count=12)]
    print(f"w3: {', '.join(image[:3])}")
    print(f"w2+w3: {', '.join(mix(orders['w2'], image)[:3])}")
```

The three questions, for example with
`uv run --extra multimodal python multimodal.py search "How many days of annual leave do I get?"`:

```text
Question: How much may a hotel in Copenhagen cost per night?
w0: handbook/travel.png, handbook/office.png, handbook/learning.png
w1: b2_table.png, handbook/travel.png, handbook/office.png
w2: b2_table.png, handbook/travel.png, handbook/office.png
w3: b2_table.png, handbook/travel.png, b3_chart.png
w2+w3: b2_table.png, handbook/travel.png, handbook/office.png

Question: How many tickets did the help desk have in March 2026?
w0: handbook/work.png, handbook/it.png, handbook/office.png
w1: b3_chart.png, handbook/work.png, handbook/office.png
w2: b3_chart.png, handbook/work.png, handbook/office.png
w3: b3_chart.png, handbook/it.png, handbook/leave.png
w2+w3: b3_chart.png, handbook/work.png, handbook/it.png

Question: How many days of annual leave do I get?
w0: handbook/leave.png, handbook/work.png
w1: handbook/leave.png, handbook/work.png
w2: handbook/leave.png, handbook/work.png
w3: handbook/leave.png, handbook/work.png, handbook/learning.png
w2+w3: handbook/leave.png, handbook/work.png, handbook/learning.png
```

Your output can differ if your check blocks other pages than ours: after `read`, the quarantine is in
`page_quarantine.json`. With Copenhagen and the help desk all ways except W0 have the right page in first place, with
the leave question all ways. The mix keeps it there and only changes what comes behind it. With the leave question the
text ways deliver only two pages: all ten candidates of the reranker come from `leave.md` and `work.md`. None of the
three questions needs a page that W3 does not know, so the problem from task 3 does not show here. It shows with a
question whose page is in quarantine, for example t022 from 7.5, "A supplier emails to say they have a new bank account
number. What do I do?": in `page_orders.jsonl` W2 has `purchasing.png` in first place, W3 does not know the page, and in
the mix it slides to place 3.

## 3. The measurement

A small file `mixing.py` in the folder of the lesson:

```python
import json

from measure import measures
from multimodal import mix

lines = [json.loads(x) for x in open("page_orders.jsonl", encoding="utf-8")]
ways = {"w2": lambda x: x["order"]["w2"], "w3": lambda x: x["order"]["w3"],
        "w2+w3": lambda x: mix(x["order"]["w2"], x["order"]["w3"])}
groups = {"image questions": [x for x in lines if x["kind"] == "image"],
          "cases from 7.5": [x for x in lines if x["kind"] != "image"]}
for name, selection in list(groups.items()):  # plus: only questions whose page W3 knows
    groups[f"{name}, visible"] = [x for x in selection
                                  if set(x["correct"]) & set(x["order"]["w3"])]
for group, selection in groups.items():
    for way, order in ways.items():
        values = [measures(order(x), set(x["correct"])) for x in selection]
        hit1, hit3, rr = (sum(v[i] for v in values) / len(values) for i in range(3))
        print(f"{group} ({len(selection)}) {way}: Hit@1 {hit1:.2f}, Hit@3 {hit3:.2f}, "
              f"MRR@3 {rr:.2f}")
```

Run it with `uv run --extra multimodal python mixing.py`. The result:

| Questions | Way | Hit@1 | Hit@3 | MRR@3 |
|---|---|---|---|---|
| Image questions (16) | w2 | 0.88 | 0.88 | 0.88 |
| | w3 | 0.88 | 0.88 | 0.88 |
| | w2+w3 | 0.88 | 0.88 | 0.88 |
| Cases from 7.5 (104) | w2 | 0.95 | 0.99 | 0.97 |
| | w3 | 0.93 | 0.96 | 0.95 |
| | w2+w3 | 0.92 | 0.97 | 0.95 |
| Image questions, visible (14) | w2 | 1.00 | 1.00 | 1.00 |
| | w3 | 1.00 | 1.00 | 1.00 |
| | w2+w3 | 1.00 | 1.00 | 1.00 |
| Cases from 7.5, visible (100) | w2 | 0.95 | 0.99 | 0.97 |
| | w3 | 0.97 | 1.00 | 0.98 |
| | w2+w3 | 0.96 | 1.00 | 0.98 |

The mix brings nothing for us. With the image questions all three ways are the same, 14 of 16 in first place: the two
questions about the notice B4 fail everywhere, because it is in quarantine. With the 104 cases the mix is a little worse
than W2 alone, 96 instead of 99 in first place and 101 instead of 103 among the first three. The rows "visible" show
why: 4 cases have their answer on `purchasing.png`. The page is in quarantine and missing from W3 altogether, and none
of the four has a second correct page. Taking only the questions whose page W3 knows, all three ways are close together.
W3 alone is even the best there, 97 of 100 in first place against 95 for W2 and 96 for the mix. With 12 pages and so few
questions these are only a few cases of difference, not a finding.

## 4. Questions to think about

**Where does the mix win, where does it lose?** Against W2 it wins 1 case and loses 4, all 4 on `purchasing.png`. The
win is t086, "Is there a commuter benefit?": W2 has the right page `office.png` only in fourth place, W3 and the mix in
first. Better than both ways the mix never is. Worse than the better way it is, apart from the four purchasing cases,
three times (t056, t087, t090), and every time W3 had the right page first and W2 had it second. Instructive is t090,
"Do I have to clock in?": W3 has `work.png` in place 1 and `office.png` in place 2, W2 exactly the other way round. Both
pages get 1/61 + 1/62 points. With a tie the order of the dictionary stays, and there the page of the text search comes
first. With only two lists such a tie happens often, here 21 of the 120 questions have one among the first three; what
wins then is decided not by the formula, but by your code.

**`purchasing.png` in quarantine.** W3 does not know the page, so W4 can never answer from it either. The text search
still knows the chapter: in the Markdown the check blocked only the one section with the notice, and `purchasing.md`
keeps its sections about orders, new suppliers and invoices. The page image can only be blocked as a whole. In the
mix `purchasing.png` therefore only gets the share from W2. In all four cases it is in first place there, that is
1/61, about 0.0164. A page that appears in both lists gets two shares: in second place in both 2/62, about 0.0323, and
even in places 10 and 12 still 1/70 + 1/72, about 0.0282. So every page that both ways know overtakes it. In t022
these are two pages, and `purchasing.png` lands in place 3; in t004, t023 and t024 it falls to places 8, 6 and 7.
Hence the 4 losses. The lesson: mixing assumes that both lists may see the same pages. Otherwise the mix punishes every
page that only one way knows. A remedy would be to mix only over the pages both know. Fixing the check is no remedy
here: the alarm is right, the page does contain the attack.

**A smaller `k`.** With `k=5` exactly the same numbers come out. With `k=1` Hit@3 for the cases rises from 0.97 to
1.00, Hit@1 stays at 0.92. Why? A small `k` weighs the first rank more. At `k=1` a page in first place in W2 alone
gets 1/2 points. A page in places 2 and 4 of the two lists gets 1/3 + 1/5, which is only a little more. So
`purchasing.png` moves up to place 2 or 3 in all four cases; for place 1 it is not enough. At `k=5` it is only 1/6,
and every page that is among the first six in both lists gets more. That is why nothing changes there. Swapped places
like in t090, on the other hand, give the same sum for every `k`. `k=60` comes from the search over many hundreds of
chunks. Whether another value is better for pages, you would have to measure on more questions that have not already
served for tuning.
