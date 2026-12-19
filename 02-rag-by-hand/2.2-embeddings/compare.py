# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "sentence-transformers==6.3.0"]
# ///
"""How similar are two sentences?"""
from sentence_transformers import SentenceTransformer

QUESTION = "How much time off do I get?"
SENTENCES = [
    "All employees have 30 days of annual leave.",
    "Core hours are between 10:00 and 15:00.",
    "Passwords belong in the password manager.",
]

model = SentenceTransformer("BAAI/bge-m3")
vectors = model.encode([QUESTION, *SENTENCES], normalize_embeddings=True)

print(f"Numbers per vector: {vectors.shape[1]}")
print(f"Length of the first vector: {(vectors[0] ** 2).sum() ** 0.5:.2f}")
for sentence, vector in zip(SENTENCES, vectors[1:]):
    print(f"{vectors[0] @ vector:.3f}  {sentence}")
