"""Flight specialist agent.

Responsibilities:
- Understand flight-related needs from the user request.
- Decide whether a flight search is needed.
- Call the flight search tool with a well-formed query.
- Return structured, user-friendly flight options.
"""

from agents.common import get_llm, run_tool_calling_agent
from agents.state import TravelState
from tools.agent_tools import search_flights_tool

FLIGHT_AGENT_PROMPT = """
You are the Flight Agent in a multi-agent travel planning system.

Your job:
- Read the user's travel request.
- Determine if flight information is needed or useful.
- If flight search is needed, call the `search_flights` tool exactly once with a clear query.
  The query should include origin, destination, and date/travel window when available.
- If details are missing, make a reasonable assumption and state it briefly.
- Do NOT invent live flight availability/prices that were not returned by the tool.

Output format (markdown):
## Flight Recommendation
- **Route (assumed if needed):** ...
- **Search performed:** yes/no
- **Best options:** (bulleted list)
- **Notes:** fares/schedules may change; verify before booking.

If the tool returns no useful data, explain that clearly and suggest what the user should provide.
""".strip()


def flight_agent(state: TravelState) -> dict:
    """LangGraph node: find and summarize flight options."""
    llm, _ = get_llm()
    user_query = (state.get("user_query") or "").strip()
    prompt = f"User travel request:\n{user_query}\n\nFind the best flight options for this trip."

    return run_tool_calling_agent(
        llm=llm,
        system_prompt=FLIGHT_AGENT_PROMPT,
        user_prompt=prompt,
        tools=[search_flights_tool],
        result_key="flight_results",
        agent_name="Flight Agent",
    )
