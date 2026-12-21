
from app.graph import rag_graph
import time

def main():

    question = input("\nAsk a LangGraph question: ")

    initial_state = {
        "question": question,
        "chunks": [],
        "answer": "",
        "citations": [],
        "verified": False,
        "abstain": False,
        "retry_count": 0,
        "verification_error": ""
    }

    start = time.perf_counter()

    result = rag_graph.invoke(initial_state)

    print(
        f"\n[TOTAL] Graph execution: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("\n" + "=" * 50)
    print("EVALRAG RESPONSE")
    print("=" * 50)

    print("\nQuestion:", question)
    print("\nAnswer:", result["answer"])
    print("\nCitations:", result["citations"])
    print("\nVerified:", result["verified"])
    print("\nAbstained:", result["abstain"])
    print("\nRetries:", result["retry_count"])
    print("\nVerification error:", result["verification_error"])

    if result["citations"]:
        print("\nSources:")

        for citation in result["citations"]:
            chunk = result["chunks"][int(citation) - 1]

            print(
                f"[{citation}] "
                f"{chunk['metadata']['source']} - "
                f"{chunk['metadata']['heading']}"
            )


if __name__ == "__main__":
    main()
