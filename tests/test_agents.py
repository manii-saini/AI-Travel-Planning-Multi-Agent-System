"""Unit tests for the specialized agent nodes.

These tests avoid real network/LLM calls by injecting fake LLMs and monkeypatching
tool implementations.
"""

from langchain_core.messages import AIMessage

from agents import final_agent as final_mod
from agents import flight_agent as flight_mod
from agents import hotel_agent as hotel_mod
from agents import itinerary_agent as itin_mod
from agents import train_agent as train_mod
from agents.common import content_to_text, parse_tool_args, run_llm_agent, run_tool_calling_agent


class FakeToolLLM:
    """Fake LLM that requests one tool call, then returns a final answer."""

    def __init__(self, tool_name: str, tool_args: dict, final_text: str):
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.final_text = final_text
        self.bound_tools = None
        self.invocations = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        # First invocation: ask for a tool call.
        if len(self.invocations) == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": self.tool_args,
                        "id": "call_1",
                    }
                ],
            )
        # Second invocation: final answer after tool result.
        return AIMessage(content=self.final_text)


class FakePlainLLM:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content=self.text)


class FakeErrorLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        raise RuntimeError("boom")


def test_content_to_text_handles_string_and_blocks():
    assert content_to_text("hello") == "hello"
    assert content_to_text([{"type": "text", "text": "hi"}, {"text": "there"}]) == "hi\nthere"


def test_parse_tool_args_handles_dict_json_and_string():
    assert parse_tool_args({"q": "x"}) == {"q": "x"}
    assert parse_tool_args('{"query": "Delhi to Goa"}') == {"query": "Delhi to Goa"}
    assert parse_tool_args("Delhi to Goa") == {"query": "Delhi to Goa"}


def test_run_tool_calling_agent_executes_tool_and_returns_result():
    llm = FakeToolLLM("demo_tool", {"query": "abc"}, "final answer")

    class DummyTool:
        name = "demo_tool"

        def invoke(self, args):
            return f"TOOL:{args['query']}"

    result = run_tool_calling_agent(
        llm=llm,
        system_prompt="sys",
        user_prompt="user",
        tools=[DummyTool()],
        result_key="out",
        agent_name="Demo Agent",
    )

    assert result["out"] == "final answer"
    assert result["llm_calls"] == 2
    assert result["agent_trace"][0]["tool_called"] is True
    assert "demo_tool" in result["agent_trace"][0]["tools"]


def test_run_tool_calling_agent_handles_tool_error_gracefully():
    llm = FakeToolLLM("demo_tool", {"query": "abc"}, "handled")

    class BrokenTool:
        name = "demo_tool"

        def invoke(self, args):
            raise ValueError("nope")

    result = run_tool_calling_agent(
        llm=llm,
        system_prompt="sys",
        user_prompt="user",
        tools=[BrokenTool()],
        result_key="out",
        agent_name="Demo Agent",
    )

    assert result["out"] == "handled"
    assert result["llm_calls"] == 2


def test_run_llm_agent_handles_missing_llm():
    result = run_llm_agent(
        llm=None,
        system_prompt="s",
        user_prompt="u",
        result_key="x",
        agent_name="X",
    )
    assert "not configured" in result["x"].lower()
    assert result["llm_calls"] == 0


def test_flight_agent_uses_tool_and_returns_structured_state(monkeypatch):
    fake_llm = FakeToolLLM(
        "search_flights",
        {"query": "flights from Delhi to Mumbai"},
        "## Flight Recommendation\n- **Best options:** Indigo 6E-123",
    )
    monkeypatch.setattr(flight_mod, "get_llm", lambda: (fake_llm, ""))

    def fake_tool(args):
        return "Airline: Indigo\nFlight No: 6E-123\n---"

    # Patch the tool's invoke to avoid real API.
    monkeypatch.setattr(flight_mod.search_flights_tool, "invoke", fake_tool)

    out = flight_mod.flight_agent({"user_query": "Delhi to Mumbai tomorrow"})

    assert "flight_results" in out
    assert "Flight Recommendation" in out["flight_results"]
    assert out["llm_calls"] >= 1
    assert out["agent_trace"][0]["agent"] == "Flight Agent"


def test_train_agent_uses_tool(monkeypatch):
    fake_llm = FakeToolLLM(
        "search_trains",
        {"query": "trains from Delhi to Jaipur"},
        "## Train Recommendation\n- **Best options:** Vande Bharat",
    )
    monkeypatch.setattr(train_mod, "get_llm", lambda: (fake_llm, ""))
    monkeypatch.setattr(train_mod.search_trains_tool, "invoke", lambda args: "Train: Vande Bharat")

    out = train_mod.train_agent({"user_query": "Delhi to Jaipur"})

    assert "Train Recommendation" in out["train_results"]
    assert out["agent_trace"][0]["agent"] == "Train Agent"


def test_hotel_agent_uses_tool(monkeypatch):
    fake_llm = FakeToolLLM(
        "search_hotels",
        {"query": "budget hotels in Jaipur"},
        "## Hotel Recommendation\n- **Top options/areas:** MI Road",
    )
    monkeypatch.setattr(hotel_mod, "get_llm", lambda: (fake_llm, ""))
    monkeypatch.setattr(hotel_mod.search_hotels_tool, "invoke", lambda args: "1. Hotel A")

    out = hotel_mod.hotel_agent({"user_query": "Jaipur trip under 5000 per night"})

    assert "Hotel Recommendation" in out["hotel_results"]
    assert out["agent_trace"][0]["agent"] == "Hotel Agent"


def test_itinerary_agent_uses_llm(monkeypatch):
    fake_llm = FakePlainLLM("## Day-wise Itinerary\nDay 1: Arrival")
    monkeypatch.setattr(itin_mod, "get_llm", lambda: (fake_llm, ""))

    out = itin_mod.itinerary_agent({
        "user_query": "3 day Jaipur trip",
        "flight_results": "flight",
        "train_results": "train",
        "hotel_results": "hotel",
    })

    assert "Day-wise Itinerary" in out["itinerary"]
    assert out["llm_calls"] == 1


def test_final_agent_combines_outputs(monkeypatch):
    fake_llm = FakePlainLLM("# Trip Plan\n## Overview\nDone")
    monkeypatch.setattr(final_mod, "get_llm", lambda: (fake_llm, ""))

    out = final_mod.final_agent({
        "user_query": "Jaipur",
        "flight_results": "f",
        "train_results": "t",
        "hotel_results": "h",
        "itinerary": "i",
    })

    assert out["final_plan"].startswith("# Trip Plan")
    assert out["llm_calls"] == 1
