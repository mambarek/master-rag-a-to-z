"""The runs from the log as a table, with model, reranker and time per question."""
import json
import sys
from pathlib import Path

LOG = Path(__file__).with_name("experiments.jsonl")


def read_log():
    """All runs, the oldest first."""
    lines = LOG.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def selection(runs, names):
    """Without names all runs; otherwise per name the latest, in the order given."""
    if not names:
        return runs
    latest = {run["name"]: run for run in runs}  # later runs overwrite earlier ones
    return [latest[n] for n in names if n in latest]


def header():
    return (f"{'Name':<20}{'Model':<12}{'Weight':>7}  {'Reranker':<9}{'Hit@1':>6}"
            f"{'MRR':>6}{'ms':>6}  Test set")


def row(run):
    s = run["settings"]
    reranker = f"{s['reranker']}@{s['candidates']}" if s["reranker"] else "-"
    name, model = run["name"][:19], s["model"][:11]  # long names shortened
    return (f"{name:<20}{model:<12}{s['weight']:>7.1f}  {reranker:<9}"
            f"{run['hit1']:>6.2f}{run['mrr']:>6.2f}{run['ms_per_question']:>6.0f}"
            f"  {run['test_set']}")


def main():
    print(header())
    for run in selection(read_log(), sys.argv[1:]):
        print(row(run))


if __name__ == "__main__":
    main()
