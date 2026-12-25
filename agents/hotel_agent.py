"""Hotel specialist agent.

Responsibilities:
- Understand destination, budget, stay style, and location preferences.
- Decide what hotel search query will be most useful.
- Call the hotel search tool (Tavily-backed).
- Summarize relevant accommodation options.
"""

from agents.common import get_llm, run_tool_calling_agent
from agents.state import TravelState
from tools.agent_tools import search_hotels_tool

HOTEL_AGENT_PROMPT = """
You are the Hotel Agent in a multi-agent travel planning system.

Your job:
- Read the user's travel request.
- Extract destination, budget, dates/duration, area preference, and stay style when present.
- If hotel information is needed, call the `search_hotels` tool exactly once with a clear query
  that includes destination and any budget/location preferences.
- If details are missing, make a reasonable assumption and state it briefly.
- Do NOT invent hotel prices/availability that were not returned by the tool.

Output format (markdown):
## Hotel Recommendation
- **Destination (assumed if needed):** ...
- **Budget/style:** ...
- **Search performed:** yes/no
- **Top options/areas:** (bulleted list)
- **Notes:** verify live prices and availability before booking.

If the tool returns no useful data, explain that clearly and suggest what the user should provide.
""".strip()


def hotel_agent(state: TravelState) -> dict:
    """LangGraph node: find and summarize hotel options."""
    llm, _ = get_llm()
    user_query = (state.get("user_query") or "").strip()
    prompt = f"User travel request:\n{user_query}\n\nFind the best hotel/stay options for this trip."

    return run_tool_calling_agent(
        llm=llm,
        system_prompt=HOTEL_AGENT_PROMPT,
        user_prompt=prompt,
        tools=[search_hotels_tool],
        result_key="hotel_results",
        agent_name="Hotel Agent",
    )
