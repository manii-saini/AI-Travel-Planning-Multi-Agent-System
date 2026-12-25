"""Itinerary planning agent.

Responsibilities:
- Use LLM reasoning to combine flight/train/hotel findings.
- Produce a practical day-wise itinerary.
- Respect budget, pace, and constraints mentioned by the user.
"""

from agents.common import get_llm, run_llm_agent
from agents.state import TravelState

ITINERARY_AGENT_PROMPT = """
You are the Itinerary Planning Agent in a multi-agent travel planning system.

Your job:
- Read the user's request and the outputs from the Flight, Train, and Hotel agents.
- Create a practical, day-wise itinerary that fits the request.
- Use the transport/hotel information provided; do not invent specific live prices or bookings.
- If some information is missing, make reasonable assumptions and label them clearly.
- Include morning/afternoon/evening suggestions where useful.
- Keep the plan realistic for travel time and budget.

Output format (markdown):
## Day-wise Itinerary
Day 1: ...
Day 2: ...
(etc.)

## Estimated Budget Notes
- short bullets

## Practical Tips
- short bullets
""".strip()


def itinerary_agent(state: TravelState) -> dict:
    """LangGraph node: generate a day-wise itinerary."""
    llm, _ = get_llm()
    prompt = f"""
User request:
{state.get('user_query', '')}

Flight agent output:
{state.get('flight_results', 'Not available')}

Train agent output:
{state.get('train_results', 'Not available')}

Hotel agent output:
{state.get('hotel_results', 'Not available')}

Create the itinerary based on these inputs.
""".strip()

    return run_llm_agent(
        llm=llm,
        system_prompt=ITINERARY_AGENT_PROMPT,
        user_prompt=prompt,
        result_key="itinerary",
        agent_name="Itinerary Agent",
    )
