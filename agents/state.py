"""Shared LangGraph state for the travel planning workflow."""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TravelState(TypedDict, total=False):
    """State passed between specialized travel agents.

    Messages are appended (not overwritten) so the full agent conversation is
    preserved for checkpoint-based memory and debugging.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    flight_results: str
    train_results: str
    hotel_results: str
    itinerary: str
    final_plan: str
    llm_calls: Annotated[int, operator.add]
    agent_trace: Annotated[list[dict[str, Any]], operator.add]
