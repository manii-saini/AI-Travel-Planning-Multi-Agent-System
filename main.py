'''
# pip install langgraph langchain langchain-openai langchain-groq langchain-community langchain-tavily psycopg[binary] psycopg_pool python-dotenv tavily-python pip install requests streamlit

# install PostgresSql and create database
# CREATE DATABASE langgraph_memeory_demo;  ( or open pgadmin4 and create database there )
'''
# LangGraph Multi-Agent Travel Booking System with Long-Term Memory

# main.py

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage

from agents.final_agent import final_agent
from agents.flight_agent import flight_agent
from agents.hotel_agent import hotel_agent
from agents.itinerary_agent import itinerary_agent
from agents.state import TravelState
from agents.train_agent import train_agent
from tools.config import get_secret, secrets_parse_error


# LLM config is loaded lazily by agents; we still expose `config_error` so the
# Streamlit UI can show a friendly setup screen instead of a redacted traceback.
api_key = get_secret("GROQ_API_KEY")
model_name = get_secret("GROQ_MODEL") or "openai/gpt-oss-20b"

config_error = ""
if not api_key:
    config_error = (
        "Missing GROQ_API_KEY. Add it to your .env file locally, or in "
        "Streamlit Cloud open your app -> Manage app -> Settings -> Secrets "
        'and add: GROQ_API_KEY = "gsk_..."'
    )
elif not api_key.startswith("gsk_"):
    config_error = (
        "GROQ_API_KEY looks invalid. A Groq API key must start with 'gsk_'. "
        "Update the value in .env or Streamlit app Secrets."
    )

if config_error and secrets_parse_error():
    config_error += (
        " Note: your Streamlit secrets file could not be parsed — make sure "
        "every value is wrapped in quotes."
    )


def _has_text(value: str) -> bool:
    return bool((value or "").strip())


def route_after_flights(state: TravelState) -> str:
    """Conditional edge: continue when we have a user query."""
    return "train_agent" if _has_text(state.get("user_query", "")) else "final_agent"


def route_after_trains(state: TravelState) -> str:
    return "hotel_agent" if _has_text(state.get("user_query", "")) else "final_agent"


def route_after_hotels(state: TravelState) -> str:
    return "itinerary_agent" if _has_text(state.get("user_query", "")) else "final_agent"


def route_after_itinerary(state: TravelState) -> str:
    # Even partial results should reach the final agent for a graceful summary.
    return "final_agent"


def build_graph() -> StateGraph:
    """Build the multi-agent travel planning graph."""
    graph = StateGraph(TravelState)

    graph.add_node("flight_agent", flight_agent)
    graph.add_node("train_agent", train_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("final_agent", final_agent)

    graph.add_edge(START, "flight_agent")
    graph.add_conditional_edges(
        "flight_agent",
        route_after_flights,
        {"train_agent": "train_agent", "final_agent": "final_agent"},
    )
    graph.add_conditional_edges(
        "train_agent",
        route_after_trains,
        {"hotel_agent": "hotel_agent", "final_agent": "final_agent"},
    )
    graph.add_conditional_edges(
        "hotel_agent",
        route_after_hotels,
        {"itinerary_agent": "itinerary_agent", "final_agent": "final_agent"},
    )
    graph.add_conditional_edges(
        "itinerary_agent",
        route_after_itinerary,
        {"final_agent": "final_agent"},
    )
    graph.add_edge("final_agent", END)
    return graph


# In-memory checkpointer: preserves conversation state per thread_id.
checkpointer = MemorySaver()
app = build_graph().compile(checkpointer=checkpointer)


def run_travel_planner(user_query: str, thread_id: str = "default") -> dict:
    """Convenience entry point for running the full agent workflow."""
    if config_error:
        raise ValueError(config_error)

    initial_state: TravelState = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "flight_results": "",
        "train_results": "",
        "hotel_results": "",
        "itinerary": "",
        "final_plan": "",
        "llm_calls": 0,
        "agent_trace": [],
    }
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(initial_state, config=config)


if __name__ == "__main__":
    def _running_in_streamlit() -> bool:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if get_script_run_ctx() is not None:
                return True
        except Exception:
            pass

        try:
            import streamlit as st

            return bool(st.runtime.exists())
        except Exception:
            return False

    if _running_in_streamlit():
        # Streamlit Cloud can be configured to launch main.py directly.
        # Execute the UI module on every rerun (a plain `import` would be
        # cached by Python and the UI would stop updating after one run).
        import runpy
        import sys
        from pathlib import Path

        # Let frontend's `from main import app` reuse this module so the
        # graph is not built a second time.
        sys.modules["main"] = sys.modules[__name__]

        runpy.run_path(
            str(Path(__file__).with_name("frontend.py")),
            run_name="__main__",
        )
    else:
        if config_error:
            raise ValueError(config_error)

        user_input = input("Enter travel request: ")
        result = run_travel_planner(user_input, thread_id="user_aarohi")

        print("\nFINAL RESPONSE:\n")
        final = result.get("final_plan") or ""
        if final:
            print(final)
        else:
            for msg in result.get("messages", []):
                if isinstance(msg, AIMessage):
                    print(msg.content)
