"""Standalone smoke check; asserting regression tests live in tests/."""
from govassist.agents.graph import vozhi_orchestrator
from langchain_core.messages import HumanMessage


def main():
    result = vozhi_orchestrator.invoke({"messages": [HumanMessage(content="hello")],
                                      "input_type": "text", "raw_query": "hello",
                                      "current_query": "hello", "rag_completed": False})
    assert result["route"] == "respond"
    assert result["rag_completed"] and result["final_package"]
    assert not result.get("retrieved_schemes")
    print("Greeting graph smoke check passed")


if __name__ == "__main__":
    main()
