"""Shows a stored point: uv run python point.py 12"""
import sys

from index import COLLECTION, connect

client = connect()
point = client.retrieve(COLLECTION, ids=[int(sys.argv[1])], with_vectors=True)[0]

print("id:     ", point.id)
for key, value in point.payload.items():
    print(f"{key + ':':<8}", value)
print("vector: ", [round(x, 3) for x in point.vector[:4]], f"… ({len(point.vector)} numbers)")

info = client.get_collection(COLLECTION)
print(f"\nCollection '{COLLECTION}': {info.points_count} points, "
      f"of which in the HNSW index: {info.indexed_vectors_count}")
