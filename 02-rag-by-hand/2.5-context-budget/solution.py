# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "sentence-transformers==6.3.0", "openai==3.62.2",
#                 "python-dotenv==1.2.4", "tokenizers==0.23.3"]
# ///
"""Sample solution 2.5: skip chunks that are too large instead of stopping.

Run it in this folder: uv run solution.py
"""
from budget import (DETAILED, LONG_QUESTION, RESERVE, build_prompt, connect, fill,
                    handbook_sections, load_embed, load_tokenizer, measure_overhead, number,
                    prompt_tokens, search, window)


def fill_gaps(tokenizer, rules, question, hits, limit, overhead):
    """Like fill, but a chunk that does not fit is skipped."""
    chosen, left_out = [], []
    for h in hits:
        prompt = build_prompt(question, chosen + [h])
        if prompt_tokens(tokenizer, rules, prompt, overhead) > limit:
            left_out.append(h)
        else:
            chosen.append(h)
    return chosen, left_out


if __name__ == "__main__":
    tok, sections = load_tokenizer(), handbook_sections()
    hits = search(LONG_QUESTION, sections, load_embed(), k=len(sections))
    overhead = measure_overhead(connect(), tok, DETAILED)
    size = window()
    for reserve in (RESERVE, 3000):
        limit = size - reserve
        for name, method in (("fill", fill), ("fill_gaps", fill_gaps)):
            chosen, _ = method(tok, DETAILED, LONG_QUESTION, hits, limit, overhead)
            prompt = build_prompt(LONG_QUESTION, chosen)
            read = prompt_tokens(tok, DETAILED, prompt, overhead)
            print(f"Reserve {number(reserve)}, {name:<10}{len(chosen):>3} chunks, "
                  f"prompt {number(read)} tokens, {limit - read} free up to the limit")
