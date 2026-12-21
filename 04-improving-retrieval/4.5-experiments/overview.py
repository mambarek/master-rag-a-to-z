"""All runs from the log as a table."""
import json
from pathlib import Path

LOG = Path(__file__).with_name("experiments.jsonl")


def read_log():
    """All runs, the oldest first."""
    lines = LOG.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main():
    print(f"{'Name':<16}{'Weight':>7}{'Candidates':>12}{'Hit@1':>7}{'MRR':>7}"
          f"  Test set  Time")
    for run in read_log():
        s = run["settings"]
        print(f"{run['name']:<16}{s['weight']:>7.1f}{s['candidates']:>12}"
              f"{run['hit1']:>7.2f}{run['mrr']:>7.2f}"
              f"  {run['test_set']}  {run['time']}")


if __name__ == "__main__":
    main()
