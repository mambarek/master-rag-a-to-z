"""Sample solution 2.2: sort out weak hits."""


def above_threshold(hits, minimum):
    """hits: list of (similarity, text)."""
    return [(score, text) for score, text in hits if score >= minimum]


if __name__ == "__main__":
    example = [(0.694, "Leave"), (0.604, "Working hours"), (0.603, "Working from home")]
    print(above_threshold(example, 0.65))
