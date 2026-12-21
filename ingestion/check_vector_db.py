
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "data" / "chroma")
)

collection = client.get_collection("langgraph_docs")

print("Collection:", collection.name)
print("Total vectors:", collection.count())

result = collection.query(
    query_texts=["What is LangGraph?"],
    n_results=3
)

for i, document in enumerate(result["documents"][0]):
    print(f"\nResult {i + 1}:")
    print(document[:300])
    print("Metadata:", result["metadatas"][0][i])
