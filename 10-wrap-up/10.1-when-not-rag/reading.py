"""New in 10.1: what grows when everything goes into the prompt?

Measures per window how long the server takes to load, to read (cold and from the cache) and
to write, and how much memory the model takes. Like timing.py from 6.5 through Ollama's own
interface; new is only num_ctx per request. With --cost it works out without a model what
every question costs as the documents grow.
"""
import argparse
import os
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
HANDBOOK = HERE.parent.parent / "handbook"
LAWS = HERE.parent.parent / "04-improving-retrieval/4.9-chunking/laws"

CHARS_PER_TOKEN = 4.2  # as in 8.5: measured 4.25 for the handbook, a little more careful
TRUNCATED = 0.75  # as in 8.5: below this share of the estimate the server has truncated
LEFT_OUT = ("purchasing.md",)  # contains the injected text from 5.3, never unchecked to the model
QUESTION = "\n\nQuestion: "
STAGES = ((3_000, 4_096), (7_000, 8_192), (14_000, 16_384), (28_000, 32_768))  # with room
ANSWER_WARM = 32  # answer tokens in the warm request: measures the writing
OTHER = "Just say: ok."  # loads the model without a common beginning with the handbook
QUESTION_COLD = "How many days of annual leave do I get per year?"
QUESTION_WARM = "Who approves a business trip?"

# For --cost: measured in 8.5, prices made up as in 2.5. Put in your own.
RAG_TOKENS = 276  # 8.5: prompt of the answer with three chunks
ALL_TOKENS = 2_319  # 8.5: whole handbook and question
FROM_CACHE = 2_295  # 8.5: of those, the same beginning
RAG_74 = 661  # measured in 10.1: all calls of the flow from 7.4, on average 2.3 per question
CHECK_ANSWER = 12  # with it: answer tokens of the checks per question (72 instead of 60)
ANSWER_TOKENS = 16  # 2.5
PRICE_PROMPT, PRICE_ANSWER = 1.0, 5.0  # £ per million tokens, made up as in 2.5
CACHE_SHARE = 0.1  # 2.5: the same beginning from the cache mostly costs a tenth
QUESTIONS_PER_DAY = 1_000
CHARS_PER_PAGE = 3_000
SIZES = (1, 10, 100)


def ollama_url(base_url):
    """http://localhost:11434/v1 becomes http://localhost:11434: without the OpenAI part."""
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def read(paths):
    return "\n\n".join(p.read_text(encoding="utf-8") for p in paths)


def texts(handbook=HANDBOOK, laws=LAWS):
    """The handbook and the filler text from the laws of 4.9, each in a fixed order."""
    hb = [p for p in sorted(Path(handbook).glob("*.md")) if p.name not in LEFT_OUT]
    return read(hb), read(sorted(Path(laws).glob("*.md")))


def estimate(text):
    return round(len(text) / CHARS_PER_TOKEN)


def beginning(handbook, filler, tokens):
    """The handbook, then as much filler text as the estimate needs to reach tokens."""
    missing = round(tokens * CHARS_PER_TOKEN) - len(handbook)
    if missing <= 0:
        return handbook + QUESTION
    return handbook + filler[:missing] + QUESTION


def request(model, text, window, answer):
    """Body for /api/chat. num_ctx sets the window for this request only."""
    return {"model": model, "messages": [{"role": "user", "content": text}],
            "stream": False, "think": False,
            "options": {"num_ctx": window, "num_predict": answer, "temperature": 0}}


def breakdown(d):
    """Ollama's timing fields (nanoseconds) in seconds and milliseconds per token."""
    write_ms = d["eval_duration"] / 1e6
    return {"load_s": d["load_duration"] / 1e9,
            "prompt": d["prompt_eval_count"],
            "from_cache": d.get("prompt_eval_cached_count") or 0,
            "read_s": d["prompt_eval_duration"] / 1e9,
            "answer": d["eval_count"],
            "ms_per_token": write_ms / d["eval_count"] if d["eval_count"] else 0}


def check(measured, estimated, window, answer):
    """Has the server read everything, and is there room left in the window for the answer?"""
    if measured < TRUNCATED * estimated:
        raise SystemExit(f"The server cut the prompt silently: it read only {measured:,} of an "
                         f"estimated {estimated:,} tokens. The stage measures something else.")
    if measured + answer > window:
        raise SystemExit(f"No room for the answer in the window of {window:,}: the prompt has "
                         f"{measured:,} tokens. Set CHARS_PER_TOKEN lower.")


def memory(ps, model):
    """From /api/ps: GB in total, GB on the graphics unit and a warning, if needed."""
    for m in ps["models"]:
        if m["name"] == model:
            total, graphics = round(m["size"] / 1e9, 1), round(m["size_vram"] / 1e9, 1)
            warning = ("" if m["size_vram"] >= m["size"] else
                       f"{model} is partly on the processor, the times are not comparable")
            return total, graphics, warning
    raise SystemExit(f"{model} is not loaded.")


def call(base, path, body=None):
    """One request to Ollama. Without a body GET, otherwise POST."""
    try:
        if body is None:
            answer = httpx.get(base + path)
        else:
            answer = httpx.post(base + path, json=body, timeout=600)
    except httpx.ConnectError:
        raise SystemExit(f"reading.py needs Ollama, not reachable: {base}")
    answer.raise_for_status()
    return answer.json()


def unload(base, model):
    """Like ollama stop, only through the interface (like models.py in 6.5)."""
    call(base, "/api/generate", {"model": model, "keep_alive": 0})


def stage(base, model, handbook, filler, tokens, window):
    """Load fresh, then read once cold and once with the same beginning from the cache."""
    unload(base, model)
    loading = breakdown(call(base, "/api/chat", request(model, OTHER, window, 1)))
    text = beginning(handbook, filler, tokens)
    cold = breakdown(call(base, "/api/chat", request(model, text + QUESTION_COLD, window, 1)))
    check(cold["prompt"], estimate(text + QUESTION_COLD), window, ANSWER_WARM)
    warm = breakdown(call(base, "/api/chat",
                          request(model, text + QUESTION_WARM, window, ANSWER_WARM)))
    gb, gb_graphics, warning = memory(call(base, "/api/ps"), model)
    return {"window": window, "tokens": cold["prompt"], "load_s": loading["load_s"],
            "cold_s": cold["read_s"], "warm_s": warm["read_s"],
            "from_cache": warm["from_cache"], "ms_per_token": warm["ms_per_token"],
            "gb": gb, "gb_graphics": gb_graphics, "warning": warning}


def measure(model, base, handbook, filler, stages=STAGES, runs=2):
    """All stages, the second run in descending order. Unload at the end, even on a stop."""
    rows = []
    try:
        for run in range(1, runs + 1):
            order = stages if run % 2 else tuple(reversed(stages))
            for tokens, window in order:
                rows.append({"run": run,
                             **stage(base, model, handbook, filler, tokens, window)})
    finally:
        try:
            unload(base, model)
        except SystemExit:
            pass  # the server is gone: then nothing is loaded any more either
    return rows


def decimal(x, places=1):
    return f"{x:.{places}f}"


def thousands(n):
    return f"{n:,}"


HEAD = (f"{'Run':>3}  {'Window':>7}  {'Tokens':>7}  {'Load':>6}  {'Read cold':>11}  "
        f"{'per 1,000':>9}  {'with cache':>10}  {'ms/token':>8}  {'Memory':>8}")


def table(rows):
    """One line per stage, warnings once below. At most 86 characters wide."""
    out = [HEAD]
    for r in rows:
        per_1000 = r["cold_s"] / r["tokens"] * 1000
        out.append(f"{r['run']:>3}  {thousands(r['window']):>7}  {thousands(r['tokens']):>7}  "
                   f"{decimal(r['load_s']):>4} s  {decimal(r['cold_s']):>9} s  "
                   f"{decimal(per_1000, 2):>7} s  {decimal(r['warm_s'], 2):>8} s  "
                   f"{decimal(r['ms_per_token']):>8}  {decimal(r['gb']):>5} GB")
    for warning in dict.fromkeys(r["warning"] for r in rows if r["warning"]):
        out.append("Note: " + warning)
    return out


def stages_up_to(limit):
    stages = tuple(s for s in STAGES if s[0] <= limit)
    if not stages:
        raise SystemExit(f"There is no stage up to {limit:,} tokens; the smallest has "
                         f"{STAGES[0][0]:,}.")
    return stages


def or_dash(x, form):
    return "–" if x is None else form(x)


def money(x):
    return decimal(x, 2)


def price(x):
    return f"{x:g}"


def handbook_chars():
    """Characters of the whole handbook, counted as in 8.5 (for the pages)."""
    return len(read(sorted(HANDBOOK.glob("*.md"))))


def per_question(times):
    """Prompt tokens per question with documents times as large. With the cache: as many
    as full tokens would cost."""
    question = ALL_TOKENS - FROM_CACHE
    return {"rag": RAG_TOKENS, "rag_74": RAG_74, "everything": times * FROM_CACHE + question,
            "cache": times * FROM_CACHE * CACHE_SHARE + question}


def pounds_per_day(tokens, answer=ANSWER_TOKENS):
    if tokens is None:
        return None
    return QUESTIONS_PER_DAY * (tokens * PRICE_PROMPT + answer * PRICE_ANSWER) / 1e6


def cost(handbook_chars, rag_74=RAG_74):
    """Two tables: tokens per question and pounds a day, per size of the documents."""
    window = STAGES[-1][1]
    head = "{:<19} {:>8} {:>8} {:>8} {:>10} {:>10}"
    out = [head.format("Tokens per question", "Pages", "RAG", "RAG 7.4", "everything",
                       "with cache")]
    pounds = [head.format("Pounds a day", "", "RAG", "RAG 7.4", "everything", "with cache")]
    for times in SIZES:
        t = {**per_question(times), "rag_74": rag_74}
        pages = times * handbook_chars / CHARS_PER_PAGE
        star = "*" if t["everything"] > window else ""
        pages = decimal(pages) if pages < 10 else thousands(round(pages))
        out.append(head.format(f"{times}x", pages,
                               thousands(t["rag"]), or_dash(t["rag_74"], thousands),
                               thousands(t["everything"]) + star,
                               thousands(round(t["cache"])) + star))
        p = {k: pounds_per_day(v) for k, v in t.items()}
        p["rag_74"] = pounds_per_day(t["rag_74"], ANSWER_TOKENS + CHECK_ANSWER)
        values = [or_dash(p[k], money) + (star if k in ("everything", "cache") else "")
                  for k in ("rag", "rag_74", "everything", "cache")]
        pounds.append(head.format(f"{times}x", "", *values))
    return out + pounds + [
        f"* fits into no window up to {thousands(window)} tokens",
        f"Assumptions: {thousands(QUESTIONS_PER_DAY)} questions a day, {ANSWER_TOKENS} answer "
        f"tokens each; £{price(PRICE_PROMPT)} per million",
        f"prompt tokens, £{price(PRICE_ANSWER)} per million answer tokens (made up); "
        f"{thousands(CHARS_PER_PAGE)} characters per page.",
        f"RAG 7.4: all calls per question, plus {CHECK_ANSWER} answer tokens of the checks "
        "(measured).",
        "Cache: the same beginning at a tenth, only from a minimum length and as long as the",
        "provider keeps it; the first write often costs more (6.5)."]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--up-to", type=int, default=STAGES[-1][0],
                        help="only stages up to this many tokens (14000 with 16 GB)")
    parser.add_argument("--runs", type=int, default=2, help="the second run in descending order")
    parser.add_argument("--cost", action="store_true", help="only work out costs, no model")
    args = parser.parse_args(argv)
    if args.cost:
        print("\n".join(cost(handbook_chars())))
        return
    base = ollama_url(os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    model = os.environ.get("LLM_MODEL", "qwen3:8b")
    handbook, filler = texts()
    rows = measure(model, base, handbook, filler, stages_up_to(args.up_to), args.runs)
    print("\n".join(table(rows)))


if __name__ == "__main__":
    main()
