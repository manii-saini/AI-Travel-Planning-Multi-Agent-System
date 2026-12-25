"""LangChain tool wrappers used by specialized agents.

These wrap the existing search implementations (QRAIL/AviationStack/Tavily)
without changing their behavior.
"""

from langchain_core.tools import tool

from tools.qrail_tool import search_flights as _search_flights_impl
from tools.qrail_tool import search_trains as _search_trains_impl
from tools.tavily_tool import tavily_search as _tavily_search_impl


@tool("search_flights")
def search_flights_tool(query: str) -> str:
    """Search available flights for a travel route or request.

    Use this when the user needs flight options, schedules, or fare guidance.
    Input should be a concise route/request like
    "flights from Delhi to Mumbai on 2026-12-20".
    """
    try:
        return _search_flights_impl(query)
    except Exception as exc:
        return f"Flight search failed: {exc}"


@tool("search_trains")
def search_trains_tool(query: str) -> str:
    """Search available trains for a travel route or request.

    Use this when the user needs train options, schedules, or fare guidance.
    Input should be a concise route/request like
    "trains from Delhi to Jaipur on 2026-12-20".
    """
    try:
        return _search_trains_impl(query)
    except Exception as exc:
        return f"Train search failed: {exc}"


@tool("search_hotels")
def search_hotels_tool(query: str) -> str:
    """Search hotel and accommodation options for a destination.

    Use this when the user needs hotels, stays, areas to stay, or budget
    accommodation suggestions. Input should include destination, dates/budget
    when available, e.g. "budget hotels in Tokyo near Shinjuku under 8000 INR".
    """
    try:
        return _tavily_search_impl(query)
    except Exception as exc:
        return f"Hotel search failed: {exc}"
