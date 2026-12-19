"""Sample solution 2.3: key figures for the section lengths."""


def length_stats(texts):
    lengths = [len(t) for t in texts]
    if not lengths:
        return {"count": 0, "mean": 0, "longest": 0}
    return {"count": len(lengths), "mean": round(sum(lengths) / len(lengths)),
            "longest": max(lengths)}


if __name__ == "__main__":
    from pathlib import Path

    from load import load

    here = Path(__file__).parent
    for limit in (100, 200, 300):
        print(limit, length_stats([s.text for s in load(here / "handbook", limit)]))
