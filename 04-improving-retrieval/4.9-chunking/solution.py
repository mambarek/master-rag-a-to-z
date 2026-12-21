"""Solution to exercise 4.9: fixed size 384, without the sentence level, percentiles,
short header line.

    uv run python solution.py fixed_384 | no_sentence_level | percentiles | header
"""
import sys

from chunking import fixed, recursive, semantic, structure
from measure import NO_SENTENCES, VARIANTS, Measurement, table, verdict_line


def no_sentence_level(text: str, size: int) -> list[str]:
    """Task 2: recursive with paragraphs, lines and words, but without sentences."""
    return recursive(text, size, separators=NO_SENTENCES)


def structure_provision_only(text: str, max_tokens: int) -> list[str]:
    """Task 4: like structure(), but the header line holds only the provision, such as
    "Regulation 12 Rest breaks"."""
    chunks = []
    for chunk in structure(text, max_tokens):
        line, _, body = chunk.partition("\n")
        chunks.append(f"{line.split(' › ')[-1]}\n{body}")
    return chunks


VARIANTS.update({  # so that Measurement.measure() knows the new names
    "fixed 384": lambda t, e: fixed(t, 384),
    "fixed 384 +10%": lambda t, e: fixed(t, 384, 0.1),
    "fixed 384 +20%": lambda t, e: fixed(t, 384, 0.2),
    "recursive 128": lambda t, e: recursive(t, 128),
    "recursive 128 no sent.": lambda t, e: no_sentence_level(t, 128),
    "semantic p80": lambda t, e: semantic(t, e, 80),
    "structure 512 prov. only": lambda t, e: structure_provision_only(t, 512),
})


def command_no_sentence_level(m):
    lines = table(m, ["recursive 128", "recursive 128 no sent.", "recursive 256",
                      "recursive 256 no sent."])
    for size in (128, 256):
        lines.append(verdict_line("", m.measure(f"recursive {size}"),
                                  m.measure(f"recursive {size} no sent."), "MRR"))
    return lines


def command_header(m):
    lines = table(m, ["structure 512 no header", "structure 512 prov. only",
                      "structure 512"])
    for old, new in (("structure 512 no header", "structure 512 prov. only"),
                     ("structure 512 prov. only", "structure 512")):
        lines.append(verdict_line("", m.measure(old), m.measure(new), "MRR"))
    return lines


COMMANDS = {
    "fixed_384": lambda m: table(m, ["fixed 256", "fixed 384", "fixed 384 +10%",
                                     "fixed 384 +20%", "fixed 512"]),
    "no_sentence_level": command_no_sentence_level,
    "percentiles": lambda m: table(m, ["semantic p80", "semantic p90", "semantic p95"],
                                   time_taken=True),
    "header": command_header,
}


def main():
    command = (sys.argv[1:] or ["fixed_384"])[0]
    print("\n".join(COMMANDS[command](Measurement())))


if __name__ == "__main__":
    main()
