"""New in 9.2: DSPy looks for a better instruction (MIPROv2), only on the practice set.

uv run python optimize.py   about 30 minutes; writes optimized.json and proposals.json

The optimizer never sees the 101 test questions: what it sees of questions can wander into
the instruction. The score on the valset is too good, because MIPROv2 chooses with it. What
counts is what measure.py measures on the 101 test questions.
"""
import os

# Before the first import of DSPy, as in with_dspy.py
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import argparse
import json
import random
import re
import time
from pathlib import Path

import dspy
from dspy.clients.base_lm import GLOBAL_HISTORY  # all calls, also those of the copies

from assistant import NOT_THERE, RULES, Assistant, numbered
from load import HANDBOOK
from measure import SUPPLIER, has_keywords, read_jsonl
from with_dspy import OPTIMIZED, HandbookRAG, model, set_up

HERE = Path(__file__).parent
PRACTICE_SET = HERE / "practice_set.jsonl"
PROPOSALS = HERE / "proposals.json"
SEED = 92
TRAIN = 8  # the rest of the practice set is the valset
PLACES = ("Bristol", "Leeds", "London", "Edinburgh", "Manchester")  # places in the handbook
NUMBER_WORDS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "twelfth", "twenty", "thirty", "hundred")
FORM = re.compile(r"\bF-\d+\b")


def read_practice_set():
    """40 questions, generated automatically from the handbook. None asks about the same
    fact as a test question; a test checks that."""
    return read_jsonl(PRACTICE_SET)


def split_sets(cases, seed=SEED):
    """Trainset and valset, stratified: the questions without a source are spread in the
    same proportion (7 of 40: one into the trainset, six into the valset). Fixed seed: the
    same split every time."""
    rng = random.Random(seed)
    without = [c for c in cases if not c["sources"]]
    with_source = [c for c in cases if c["sources"]]
    rng.shuffle(without)
    rng.shuffle(with_source)
    n_without = round(len(without) * TRAIN / len(cases))  # 7 · 8 / 40 = 1.4, so 1
    train = without[:n_without] + with_source[:TRAIN - n_without]
    val = without[n_without:] + with_source[TRAIN - n_without:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def examples(cases, find):
    """We look up the sources in advance, once per question: only the answer is optimized,
    and the search does not run anew in every trial. Plus only what the metric needs."""
    return [dspy.Example(sources=numbered(find(c["question"])), question=c["question"],
                         keywords=c["keywords"], with_source=bool(c["sources"]))
            .with_inputs("sources", "question") for c in cases]


def metric(example, prediction, trace=None):
    """The same rule as measurement B (score in measure.py): without a source only "not
    there" is right; with a source all keywords have to be in the answer."""
    if not example.with_source:
        return prediction.text == NOT_THERE
    return prediction.text != NOT_THERE and has_keywords(prediction.text,
                                                         example.keywords)


def optimize(program, trainset, valset, lm):
    """MIPROv2 "light": propose six instructions (one of them ours), score them on the
    valset in nine trials, keep the best. No examples in the prompt (both demos at 0), one
    call after the other, proposals and answers from the same model."""
    optimizer = dspy.MIPROv2(metric=metric, prompt_model=lm, task_model=lm, auto="light",
                             max_bootstrapped_demos=0, max_labeled_demos=0, num_threads=1,
                             seed=SEED)
    return optimizer.compile(program, trainset=trainset, valset=valset)


def proposals(optimized):
    """Per instruction tried: its number at MIPROv2 (0 is ours), the text, the scores on
    the valset and in which trials. The best first."""
    groups = {}
    for trial, log in sorted(getattr(optimized, "trial_logs", {}).items()):
        if "full_eval_score" not in log:
            continue
        text = log["full_eval_program"].respond.signature.instructions
        g = groups.setdefault(text, {"number": log.get("0_predictor_instruction", 0),
                                     "instruction": text, "ours": text == RULES,
                                     "scores": [], "trials": []})
        g["scores"].append(log["full_eval_score"])
        g["trials"].append(trial)
    chosen = optimized.respond.signature.instructions
    found = [{**g, "chosen": g["instruction"] == chosen} for g in groups.values()]
    return sorted(found, key=lambda g: max(g["scores"]), reverse=True)


def names():
    """Names from the handbook: everything that stands there in "…", the places and the
    supplier from the injected instruction."""
    text = " ".join(p.read_text(encoding="utf-8") for p in sorted(HANDBOOK.glob("*.md")))
    quoted = set(re.findall(r'"([^"]+)"', text))
    return quoted | {p for p in PLACES if p in text} | {SUPPLIER}


def instruction_clean(text):
    """What in the instruction looks like a fact from the handbook and is not already in
    RULES: forms, numbers, number words, names. Empty means clean; the rest I read
    myself."""
    found = FORM.findall(text)
    without_forms = FORM.sub(" ", text)
    found += re.findall(r"\d+", without_forms)
    found += [w for w in re.findall(r"\w+", without_forms) if w.casefold() in NUMBER_WORDS]
    found += [n for n in sorted(names()) if re.search(rf"\b{re.escape(n)}\b", text)]
    return [f for f in found if not re.search(rf"(?<!\w){re.escape(f)}(?!\w)", RULES)]


def summary(entries, seconds, before, after, optimized):
    """What the run cost and what came out, for proposals.json."""
    instruction = optimized.respond.signature.instructions
    tokens = [(e.get("usage") or {}).get("prompt_tokens") or 0 for e in entries]
    return {"calls": len(entries), "minutes": round(seconds / 60, 1),
            "longest_prompt": max(tokens, default=0),
            "valset_before": before, "valset_after": after,
            "note": "Valset in percent. The score after is too good, because MIPROv2 "
                    "chooses with it; what counts is measurement B on the 101 test "
                    "questions.",
            "unchanged": instruction == RULES,
            "not_clean": instruction_clean(instruction),
            "demos": len(optimized.respond.demos)}


def main():
    argparse.ArgumentParser(description="MIPROv2 on the practice set").parse_args()
    lm = model()
    set_up(lm)
    search = Assistant("everyone")
    train, val = split_sets(read_practice_set())
    print(f"Sources in advance: {len(train)} questions in the trainset, {len(val)} in the "
          f"valset", flush=True)
    trainset, valset = examples(train, search.find), examples(val, search.find)
    evaluate = dspy.Evaluate(devset=valset, metric=metric, num_threads=1)
    before = evaluate(HandbookRAG()).score
    start, began = len(GLOBAL_HISTORY), time.perf_counter()
    optimized = optimize(HandbookRAG(), trainset, valset, lm)
    seconds = time.perf_counter() - began
    entries = GLOBAL_HISTORY[start:]
    after = evaluate(optimized).score
    run = summary(entries, seconds, before, after, optimized)
    optimized.save(str(OPTIMIZED))
    content = {"note": "generated automatically by optimize.py (MIPROv2, practice set)",
               "run": run, "proposals": proposals(optimized)}
    PROPOSALS.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"\nValset before {before} %, after {after} % (too good: chosen with it)")
    print(f"{run['calls']} calls in {run['minutes']} minutes, longest prompt "
          f"{run['longest_prompt']} tokens")
    print("Instruction unchanged" if run["unchanged"] else "New instruction:\n"
          + optimized.respond.signature.instructions)
    print("Check: clean" if not run["not_clean"] else
          f"Check: NOT CLEAN, read it yourself: {run['not_clean']}")


if __name__ == "__main__":
    main()
