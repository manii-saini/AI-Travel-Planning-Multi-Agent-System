'''
# pip install langgraph langchain langchain-openai langchain-groq langchain-community langchain-tavily psycopg[binary] psycopg_pool python-dotenv tavily-python pip install requests streamlit

# install PostgresSql and create database
# CREATE DATABASE langgraph_memeory_demo;  ( or open pgadmin4 and create database there )
'''
# LangGraph Multi-Agent Travel Booking System with Long-Term Memory

# main.py

import operator
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights
from tools.train_tool import search_trains
from tools.config import get_secret, secrets_parse_error


# LLM config — read from .env locally or Streamlit secrets on Cloud.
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

# Don't crash on import inside Streamlit; the UI shows `config_error` instead.
llm = None if config_error else ChatGroq(model=model_name, api_key=api_key)


def _require_llm():
    if llm is None:
        raise RuntimeError(config_error or "LLM is not configured.")
    return llm

# State
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    train_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int


# Flight Agent
def flight_agent(state: TravelState):
    query = state["user_query"]
    flight_data = search_flights(query)
    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content=f"Flight results fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# Train Agent
def train_agent(state: TravelState):
    query = f"Train options for {state['user_query']}"
    train_data = search_trains(query)
    return {
        "train_results": train_data,
        "messages": [
            AIMessage(content="Train results fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# Hotel Agent
def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"
    hotel_results = tavily_search(query)

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# Itinerary Agent
def itinerary_agent(state: TravelState):

    prompt = f"""
    Create a travel itinerary.
    User Query:
    {state['user_query']}

    Flight Results:
    {state['flight_results']}

    Train Results:
    {state['train_results']}

    Hotel Results:
    {state['hotel_results']}
    """

    response = _require_llm().invoke([
        SystemMessage(
            content="You are an expert travel planner"
        ),
        HumanMessage(content=prompt)
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# Final Response Agent
def final_agent(state: TravelState):

    final_prompt = f"""
    Generate final travel response.

    Flights:
    {state['flight_results']}

    Trains:
    {state['train_results']}

    Hotels:
    {state['hotel_results']}

    Itinerary:
    {state['itinerary']}
    """

    response = _require_llm().invoke([
        HumanMessage(content=final_prompt)
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("train_agent", train_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "train_agent")
graph.add_edge("train_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)


# Persistent connection so both CLI and Streamlit can share the compiled app.
# Must be autocommit=True because LangGraph migrations run CREATE INDEX CONCURRENTLY,
# which is not allowed inside an active transaction block.
# In-memory checkpointer: no PostgreSQL required
checkpointer = MemorySaver()

app = graph.compile(checkpointer=checkpointer)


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

        config = {
            "configurable": {
                "thread_id": "user_aarohi"
            }
        }

        user_input = input("Enter travel request: ")

        result = app.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ],
                "user_query": user_input,
                "flight_results": "",
                "train_results": "",
                "hotel_results": "",
                "itinerary": "",
                "llm_calls": 0
            },
            config=config
        )

        print("\nFINAL RESPONSE:\n")

        for msg in result["messages"]:
            print(msg.content)