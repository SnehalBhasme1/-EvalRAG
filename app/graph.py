
from langgraph.graph import StateGraph, START, END

from app.state import RAGState

from app.nodes import (
    retrieve_node,
    generate_node,
    verify_node,
    abstain_node
)


def route_after_retrieval(state):

    if state["abstain"]:
        return "abstain"

    return "generate"

def route_after_verification(state):

    if state.get("verified", False):
        return END

    if state.get("retry_count", 0) >= 2:
        return "abstain"

    print("\n[RETRY] Regenerating answer...")
    return "generate"


def build_graph():

    workflow = StateGraph(RAGState)

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify", verify_node)
    workflow.add_node("abstain", abstain_node)

    # Define edges
    workflow.add_edge(START, "retrieve")

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "generate": "generate",
            "abstain": "abstain"
        }
    )

    workflow.add_edge("generate", "verify")

    workflow.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            END: END,
            "generate": "generate",
            "abstain": "abstain"
        }
    )

    workflow.add_edge("abstain", END)

    return workflow.compile()


rag_graph = build_graph()
