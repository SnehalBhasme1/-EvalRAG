import os
import re
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.retriever import Retriever

load_dotenv()

retriever = Retriever()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0,
    max_tokens=500
)


def retrieve_node(state):
    print("\n[RETRIEVE] Searching documentation...")

    start = time.perf_counter()

    result = retriever.retrieve(state["question"])

    elapsed = time.perf_counter() - start
    print(f"[RETRIEVE] Completed in {elapsed:.2f}s")

    chunks = result.get("chunks", [])

    print(f"[RETRIEVE] Retrieved {len(chunks)} chunks")

    return {
        "chunks": chunks,
        "abstain": result.get("abstain", False),
        "answer": "",
        "citations": [],
        "verified": False,
        "retry_count": 0,
        "verification_error": ""
    }

import time



def generate_node(state):
    """Generate a concise, evidence-grounded answer."""

    print("\n[GENERATE] Generating answer...")

    question = state["question"]
    chunks = state.get("chunks", [])
    retry_count = state.get("retry_count", 0)
    verification_error = state.get("verification_error", "")

    if not chunks:
        return {
            "answer": "I don't know.",
            "citations": [],
            "verified": False,
            "abstain": True
        }

    # Use only the most relevant retrieved chunks
    context_parts = []

    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{index}] {chunk['text'][:2000]}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a reliable RAG assistant.

Answer using ONLY the context below.

Rules:
1. Cite every factual claim using [1], [2], etc.
2. Always use normal square brackets for citations.
3. Use only citation numbers provided in the context.
4. Never invent facts or citations.

Context:
{context}

Question:
{question}

Previous verification error:
{verification_error}

Give a concise answer.
"""

    try:
        start = time.perf_counter()

        response = llm.invoke(prompt)

        elapsed = time.perf_counter() - start

        answer = response.content.strip()

        print(f"[GENERATE] Completed in {elapsed:.2f}s")
        print(f"[GENERATE] Tokens used: {response.usage_metadata}")

        return {
            "answer": answer,
            "retry_count": retry_count + 1,
            "abstain": False
        }

    except Exception as e:
        print(f"[GENERATE] Error: {e}")

        return {
            "answer": "I don't know.",
            "citations": [],
            "verified": False,
            "abstain": True,
            "verification_error": str(e)
        }



def verify_node(state):
    """Verify citations and handle abstention safely."""

    print("\n[VERIFY] Checking citations...")

    answer = state.get("answer", "").strip()
    chunks = state.get("chunks", [])

    print("\nGenerated answer:", answer)

    citation_ids = re.findall(r"(?:\[|【)(\d+)(?:\]|】)", answer)

    # 1. Handle intentional abstention
    if re.fullmatch(
        r"i don't know[.!]?",
        answer,
        re.IGNORECASE
    ):
        print("[VERIFY] Model abstained due to insufficient evidence.")

        return {
            "verified": True,
            "citations": [],
            "verification_error": "",
            "abstain": True
        }

    # 2. Check whether citations exist
    if not citation_ids:
        print("[VERIFY] No citations found.")

        return {
            "verified": False,
            "citations": [],
            "verification_error": "No citations found.",
            "abstain": False
        }

    # 3. Identify valid citation IDs
    valid_ids = {
        str(index)
        for index in range(1, len(chunks) + 1)
    }

    # 4. Check for invalid citation references
    invalid_ids = [
        citation
        for citation in citation_ids
        if citation not in valid_ids
    ]

    if invalid_ids:
        error = f"Invalid citation IDs: {invalid_ids}"

        print(f"[VERIFY] {error}")

        return {
            "verified": False,
            "citations": citation_ids,
            "verification_error": error,
            "abstain": False
        }

    # 5. All citation IDs are valid
    print("[VERIFY] All citations are valid.")

    return {
        "verified": True,
        "citations": list(dict.fromkeys(citation_ids)),
        "verification_error": "",
        "abstain": False
    }



def abstain_node(state):
    """Return a safe response when verification fails."""

    print("\n[ABSTAIN] Returning safe response...")

    return {
        "answer": "I don't know. I couldn't verify a reliable answer.",
        "citations": [],
        "abstain": True
    }
