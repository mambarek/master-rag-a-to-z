"""Compare two runs from the log: question by question, plus a bootstrap."""
import sys

import numpy as np

from experiment import read_test_set
from overview import read_log


def find(name):
    """The most recent run with this name."""
    runs = [run for run in read_log() if run["name"] == name]
    if not runs:
        sys.exit(f"No run named {name} in the log")
    return runs[-1]


def bootstrap(old, new, draws=10_000):
    """Range in which the difference in Hit@1 lies in 95 of 100 draws."""
    diff = (new == 1).astype(float) - (old == 1)  # per question: +1, 0 or -1
    rng = np.random.default_rng(0)
    samples = rng.integers(0, len(diff), size=(draws, len(diff)))  # with replacement
    means = diff[samples].mean(axis=1)  # one difference per draw
    return np.percentile(means, [2.5, 97.5])


def main():
    a, b = find(sys.argv[1]), find(sys.argv[2])
    if a["test_set"] != b["test_set"]:
        sys.exit("Different test sets: these runs cannot be compared")
    old, new = np.array(a["ranks"]), np.array(b["ranks"])

    if "-v" in sys.argv:  # the single cases
        questions = read_test_set()
        for i in np.flatnonzero(old != new):
            print(f"rank {old[i]:>2} -> {new[i]:<2} {questions[i]['question']}")
    print(f"better {(new < old).sum()}  worse {(new > old).sum()}  "
          f"same {(new == old).sum()}")

    low, high = bootstrap(old, new)
    if low == high == 0:
        verdict = "no difference"
    elif low > 0 or high < 0:
        verdict = "holds"
    else:
        verdict = "may be chance"
    print(f"Hit@1 {a['hit1']:.2f} -> {b['hit1']:.2f}: "
          f"95 % between {low:+.2f} and {high:+.2f}, {verdict}")


if __name__ == "__main__":
    main()
