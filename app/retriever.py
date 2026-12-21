
from pathlib import Path

import chromadb

from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "langgraph_docs"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3
SIMILARITY_THRESHOLD = 0.25


class Retriever:

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

        self.client = chromadb.PersistentClient(
            path=str(DB_DIR)
        )

        self.collection = self.client.get_collection(
            COLLECTION_NAME
        )

    def retrieve(self, question):

        query_embedding = self.model.encode(
            question,
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []

        print("\n[RETRIEVAL DEBUG]")
        print("Question:", question)

        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            similarity = 1 - distance

            chunk = {
                "text": document,
                "metadata": metadata,
                "similarity": round(similarity, 4)
            }

            retrieved_chunks.append(chunk)

        print("Total retrieved:", len(retrieved_chunks))

        for index, chunk in enumerate(retrieved_chunks, 1):
            print(f"\nChunk [{index}]")
            print("Similarity:", chunk["similarity"])
            print("Source:", chunk["metadata"].get("source"))
            print("Heading:", chunk["metadata"].get("heading"))
            print("Content:", chunk["text"][:200])

        relevant_chunks = [
            chunk for chunk in retrieved_chunks
            if chunk["similarity"] >= SIMILARITY_THRESHOLD
        ]

        print("\nRelevant chunks:", len(relevant_chunks))
        print("Threshold:", SIMILARITY_THRESHOLD)

        return {
            "question": question,
            "chunks": relevant_chunks,
            "abstain": len(relevant_chunks) == 0
        }
