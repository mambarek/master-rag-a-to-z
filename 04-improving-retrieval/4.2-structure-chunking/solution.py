"""Solution 4.2: Which maximum length suits structure-aware chunking?"""
import compare
from document import by_structure

compare.VARIANTS = [
    (f"structure {n}", by_structure, n) for n in (100, 150, 200, 300, 500)
] + [("structure, whole sections", by_structure, 10_000)]

if __name__ == "__main__":
    compare.main()
