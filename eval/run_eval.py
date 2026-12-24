
import json
import time
from pathlib import Path

from app.graph import rag_graph


EVAL_DIR = Path(__file__).resolve().parent


def evaluate():

    with open(EVAL_DIR / "questions.json", encoding="utf-8") as file:
        questions = json.load(file)

    results = []

    for item in questions:

        question = item["question"]

        print(f"\nEvaluating Q{item['id']}: {question}")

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

        try:
            result = rag_graph.invoke(initial_state)

            latency = time.perf_counter() - start

            expected_abstain = item["expected_abstain"]

            passed = (
                result["abstain"]
                if expected_abstain
                else result["verified"] and not result["abstain"]
            )

            record = {
                "id": item["id"],
                "question": question,
                "answer": result["answer"],
                "citations": result["citations"],
                "verified": result["verified"],
                "abstained": result["abstain"],
                "expected_abstain": expected_abstain,
                "passed": passed,
                "retries": result["retry_count"],
                "latency_seconds": round(latency, 2),
                "verification_error": result["verification_error"],
                "error": None
            }

            print(f"Passed: {passed}")
            print(f"Latency: {latency:.2f}s")

        except Exception as error:

            record = {
                "id": item["id"],
                "question": question,
                "expected_abstain": item["expected_abstain"],
                "passed": False,
                "error": str(error)
            }

            print(f"Evaluation error: {error}")

        results.append(record)

    total = len(results)

    successful = [
        r for r in results if r["error"] is None
    ]

    completed = len(successful)

    passed = sum(r["passed"] for r in results)

    verified = sum(r["verified"] for r in successful)

    abstained = sum(r["abstained"] for r in successful)

    correct_abstentions = sum(
        r["abstained"] and r["expected_abstain"]
        for r in successful
    )

    expected_abstentions = sum(
        r["expected_abstain"] for r in results
    )

    summary = {
        "total_questions": total,
        "completed_questions": completed,
        "execution_errors": total - completed,
        "passed_questions": passed,
        "pass_rate": round(passed / total * 100, 2) if total else None,
        "citation_verification_rate": round(
            verified / completed * 100, 2
        ) if completed else None,
        "abstention_rate": round(
            abstained / completed * 100, 2
        ) if completed else None,
        "expected_abstention_success_rate": round(
            correct_abstentions / expected_abstentions * 100, 2
        ) if expected_abstentions else None,
        "average_latency_seconds": round(
            sum(r["latency_seconds"] for r in successful) / completed, 2
        ) if completed else None,
        "average_retries": round(
            sum(r["retries"] for r in successful) / completed, 2
        ) if completed else None
    }

    report = {
        "summary": summary,
        "results": results
    }

    with open(
        EVAL_DIR / "results.json", "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 50)
    print("EVALRAG EVALUATION SUMMARY")
    print("=" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nResults saved to eval/results.json")


if __name__ == "__main__":
    evaluate()
