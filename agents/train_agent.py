"""Train specialist agent.

Responsibilities:
- Understand train/rail travel needs from the user request.
- Decide whether train search is needed.
- Call the train search tool with a clear route query.
- Return structured train options.
"""

from agents.common import get_llm, run_tool_calling_agent
from agents.state import TravelState
from tools.agent_tools import search_trains_tool

TRAIN_AGENT_PROMPT = """
You are the Train Agent in a multi-agent travel planning system.

Your job:
- Read the user's travel request.
- Determine if train information is needed or useful.
- If train search is needed, call the `search_trains` tool exactly once with a clear query.
  The query should include origin, destination, and date/travel window when available.
- If details are missing, make a reasonable assumption and state it briefly.
- Do NOT invent live train availability/prices not returned by the tool.

Output format (markdown):
## Train Recommendation
- **Route (assumed if needed):** ...
- **Search performed:** yes/no
- **Best options:** (bulleted list)
- **Notes:** schedules/fares may change; verify before booking.

If the tool returns no useful data, explain that clearly and suggest what the user should provide.
""".strip()


def train_agent(state: TravelState) -> dict:
    """LangGraph node: find and summarize train options."""
    llm, _ = get_llm()
    user_query = (state.get("user_query") or "").strip()
    prompt = f"User travel request:\n{user_query}\n\nFind the best train options for this trip."

    return run_tool_calling_agent(
        llm=llm,
        system_prompt=TRAIN_AGENT_PROMPT,
        user_prompt=prompt,
        tools=[search_trains_tool],
        result_key="train_results",
        agent_name="Train Agent",
    )
