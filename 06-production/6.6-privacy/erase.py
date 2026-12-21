"""New in 6.6: access and erasure. Searches the places the script knows and names the rest.

    uv run python erase.py --case DP-2026-017           count only (inventory)
    uv run python erase.py --case DP-2026-017 --erase   erase, count again

The script asks for the search terms; as an argument they would end up in the terminal's
history.
To erase, the API must be stopped.
"""
import argparse
import json
import socket
from datetime import datetime
from pathlib import Path

from index import connect
from tracing import open_private, rewrite

HERE = Path(__file__).parent
TRACES = {"Traces 6.6": HERE / "traces.jsonl",  # the API from 6.5 ran first
          "Traces 6.5": HERE.parent / "6.5-cost-latency-caching" / "traces.jsonl"}
CACHE = "answer_cache"
HANDBOOK = "handbook"
LOG = HERE / "erasure_log.jsonl"
OPEN = [  # places the script cannot reach: name them instead of keeping quiet
    "Qdrant snapshots",
    "Backups of Qdrant and of traces.jsonl",
    "Model server: the prompt in memory, newer versions also on disk",
    "Server log: address and path, matched to the trace by a timestamp from operations",
    "Langfuse, if used (6.4)",
    "Traces of other lessons, such as 6.3 and 6.4",
    "Caches of other tools, such as tools_cache/ from 6.5",
    "Terminal history",
]


def terms(text):
    return [t.strip() for t in text.split(",") if t.strip()]


def matches(text, terms):
    """Is one of the terms in the text? Ignoring upper and lower case."""
    return any(t.casefold() in text.casefold() for t in terms)


def texts(value):
    """All texts of a trace, without the keys: otherwise "reason" would match every line."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from texts(v)


def line_matches(line, terms):
    try:
        content = " ".join(texts(json.loads(line)))
    except ValueError:
        content = line  # unreadable: when in doubt, search the whole line
    return matches(content, terms)


def lines_with(path, terms):
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(line_matches(line, terms) for line in lines)


def traces_without(path, terms):
    """Rewrites the file without the traces that contain a term. Returns the number."""
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    keep = [line for line in lines if not line_matches(line, terms)]
    rewrite(path, keep)
    return len(lines) - len(keep)


def points_with(client, collection, fields, terms):
    """Reads all points without vectors and counts those that contain a term."""
    if not client.collection_exists(collection):
        return 0
    count, offset = 0, None
    while True:
        points, offset = client.scroll(collection, limit=256, offset=offset,
                                       with_payload=fields, with_vectors=False)
        count += sum(matches(" ".join(str(p.payload.get(f, "")) for f in fields), terms)
                     for p in points)
        if offset is None:
            return count


def inventory(client, terms):
    counts = {place: lines_with(path, terms) for place, path in TRACES.items()}
    counts["Answer cache"] = points_with(client, CACHE, ["question", "answer", "evidence"],
                                         terms)
    counts["Handbook (count only)"] = points_with(client, HANDBOOK, ["provenance", "text"],
                                                  terms)
    return counts


def erase(client, terms):
    """Traces without the hits, the cache completely: only then is the text gone from all of
    Qdrant's files. The handbook is changed at the source and synchronised as in 6.2."""
    for path in TRACES.values():
        traces_without(path, terms)
    if client.collection_exists(CACHE):
        client.delete_collection(CACHE)  # the API creates it again at the next start


def snapshots(client):
    count = len(client.list_full_snapshots())
    for collection in (CACHE, HANDBOOK):
        if client.collection_exists(collection):
            count += len(client.list_snapshots(collection))
    return count


def api_running(port=8080):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def log(case, before, after, still_open, now=None):
    """Records the erasure: when, why, how much at which place. Without the search terms,
    otherwise the data would be in a file again straight away."""
    stamp = (now or datetime.now()).isoformat(timespec="seconds")
    entry = {"time": stamp, "case": case, "before": before, "after": after,
             "open": still_open}
    with open_private(LOG, "a") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="reference of the request")
    parser.add_argument("--erase", action="store_true")
    args = parser.parse_args()
    if args.erase and api_running():
        raise SystemExit("The API is still running (port 8080). Stop it first, then erase.")
    search = terms(input("Search terms, separated by commas: "))
    if not search:
        raise SystemExit("No search terms.")
    client = connect()
    before = inventory(client, search)
    still_open = [f"{OPEN[0]}: {snapshots(client)}"] + OPEN[1:]
    if not args.erase:
        print(f"{'Place':<24}{'Hits':>7}")
        for place, count in before.items():
            print(f"{place:<24}{count:>7}")
        return
    if api_running():  # once more: it could have been started during the input
        raise SystemExit("The API is still running (port 8080). Stop it first, then erase.")
    erase(client, search)
    after = inventory(client, search)
    print(f"{'Place':<24}{'before':>7}{'after':>9}")
    for place in before:
        print(f"{place:<24}{before[place]:>7}{after[place]:>9}")
    print("Still open, please check yourself:")
    for place in still_open:
        print(f"- {place}")
    log(args.case, before, after, still_open)
    print(f"Log: {LOG.name} (without search terms)")


if __name__ == "__main__":
    main()
