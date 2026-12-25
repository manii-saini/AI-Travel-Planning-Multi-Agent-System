"""Workflow/graph tests for the multi-agent LangGraph app."""

from langchain_core.messages import AIMessage

import main
from agents import final_agent as final_mod
from agents import flight_agent as flight_mod
from agents import hotel_agent as hotel_mod
from agents import itinerary_agent as itin_mod
from agents import train_agent as train_mod


class FakeToolLLM:
    def __init__(self, tool_name: str, final_text: str):
        self.tool_name = tool_name
        self.final_text = final_text
        self.invocations = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        if len(self.invocations) == 1:
            return AIMessage(content="", tool_calls=[{"name": self.tool_name, "args": {"query": "q"}, "id": "1"}])
        return AIMessage(content=self.final_text)


class FakePlainLLM:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return AIMessage(content=self.text)


def test_graph_compiles_and_exposes_expected_nodes():
    # The compiled app should contain our agent nodes.
    node_names = set(main.app.get_graph().nodes.keys())
    assert {"flight_agent", "train_agent", "hotel_agent", "itinerary_agent", "final_agent"}.issubset(node_names)


def test_workflow_runs_end_to_end_with_fake_agents(monkeypatch):
    monkeypatch.setattr(flight_mod, "get_llm", lambda: (FakeToolLLM("search_flights", "## Flight Recommendation\nok"), ""))
    monkeypatch.setattr(train_mod, "get_llm", lambda: (FakeToolLLM("search_trains", "## Train Recommendation\nok"), ""))
    monkeypatch.setattr(hotel_mod, "get_llm", lambda: (FakeToolLLM("search_hotels", "## Hotel Recommendation\nok"), ""))
    monkeypatch.setattr(itin_mod, "get_llm", lambda: (FakePlainLLM("## Day-wise Itinerary\nDay 1"), ""))
    monkeypatch.setattr(final_mod, "get_llm", lambda: (FakePlainLLM("# Trip Plan\n## Overview\nok"), ""))

    # Avoid real network calls from tools.
    monkeypatch.setattr(flight_mod.search_flights_tool, "invoke", lambda args: "flight-data")
    monkeypatch.setattr(train_mod.search_trains_tool, "invoke", lambda args: "train-data")
    monkeypatch.setattr(hotel_mod.search_hotels_tool, "invoke", lambda args: "hotel-data")

    result = main.app.invoke(
        {
            "messages": [main.HumanMessage(content="Plan a 2 day Delhi to Jaipur trip")],
            "user_query": "Plan a 2 day Delhi to Jaipur trip",
            "flight_results": "",
            "train_results": "",
            "hotel_results": "",
            "itinerary": "",
            "final_plan": "",
            "llm_calls": 0,
            "agent_trace": [],
        },
        config={"configurable": {"thread_id": "test-thread"}},
    )

    assert result["flight_results"]
    assert result["train_results"]
    assert result["hotel_results"]
    assert "Day-wise Itinerary" in result["itinerary"]
    assert result["final_plan"].startswith("# Trip Plan")
    assert result["llm_calls"] > 0
    assert len(result["agent_trace"]) == 5


def test_workflow_handles_missing_llm_gracefully(monkeypatch):
    monkeypatch.setattr(flight_mod, "get_llm", lambda: (None, "missing"))
    monkeypatch.setattr(train_mod, "get_llm", lambda: (None, "missing"))
    monkeypatch.setattr(hotel_mod, "get_llm", lambda: (None, "missing"))
    monkeypatch.setattr(itin_mod, "get_llm", lambda: (None, "missing"))
    monkeypatch.setattr(final_mod, "get_llm", lambda: (None, "missing"))

    result = main.app.invoke(
        {
            "messages": [main.HumanMessage(content="Trip")],
            "user_query": "Trip",
            "flight_results": "",
            "train_results": "",
            "hotel_results": "",
            "itinerary": "",
            "final_plan": "",
            "llm_calls": 0,
            "agent_trace": [],
        },
        config={"configurable": {"thread_id": "missing-llm"}},
    )

    assert "not configured" in result["flight_results"].lower()
    assert "not configured" in result["final_plan"].lower()
    assert result["llm_calls"] == 0


def test_run_travel_planner_raises_for_missing_config(monkeypatch):
    monkeypatch.setattr(main, "config_error", "Missing GROQ_API_KEY")
    try:
        main.run_travel_planner("hello", thread_id="x")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "GROQ_API_KEY" in str(exc)
