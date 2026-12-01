"""One bounded graph for normal, streamed and WhatsApp execution."""
from langgraph.graph import END, START, StateGraph

from govassist.agents.nodes import document_agent, llm_agent, main_agent, rag_agent
from govassist.agents.state import AgentState


def route_after_main(state: AgentState):
    if state.get("rag_completed"):
        return END
    route = state.get("route")
    if route == "document":
        return "DocumentAgent"
    if route in {"retrieve", "document_answer"}:
        return "LLMAgent"
    raise ValueError("Invalid graph routing state")


def route_after_llm(state: AgentState):
    return END if state.get("rag_completed") else "RAGAgent"


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("MainAgent", main_agent)
    builder.add_node("DocumentAgent", document_agent)
    builder.add_node("LLMAgent", llm_agent)
    builder.add_node("RAGAgent", rag_agent)
    builder.add_edge(START, "MainAgent")
    builder.add_edge("DocumentAgent", "MainAgent")
    builder.add_conditional_edges("MainAgent", route_after_main)
    builder.add_conditional_edges("LLMAgent", route_after_llm)
    builder.add_edge("RAGAgent", "LLMAgent")
    # Explicit bounded history is loaded from SQLite by the execution adapter. Avoid two divergent memories.
    return builder.compile()


govassist_graph = build_graph()
vozhi_orchestrator = govassist_graph
