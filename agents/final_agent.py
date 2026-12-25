"""Final response agent.

Responsibilities:
- Combine outputs from all specialized agents.
- Produce a clear, structured final travel plan for the UI/PDF.
- Keep the response grounded in agent outputs.
"""

from agents.common import get_llm, run_llm_agent
from agents.state import TravelState

FINAL_AGENT_PROMPT = """
You are the Final Travel Planning Agent.

Your job:
- Combine the Flight, Train, Hotel, and Itinerary agent outputs into one final travel plan.
- Make the answer clear, structured, and ready to show in a UI and export to PDF.
- Do not invent bookings, live prices, or confirmed availability.
- If any section is missing, say so plainly.

Output format (markdown):
# Trip Plan
## Overview
## Flights
## Trains
## Hotels
## Day-wise Plan
## Budget & Booking Notes
## Next Steps
""".strip()


def final_agent(state: TravelState) -> dict:
    """LangGraph node: produce the final user-facing travel plan."""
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

Itinerary agent output:
{state.get('itinerary', 'Not available')}

Create the final travel plan.
""".strip()

    result = run_llm_agent(
        llm=llm,
        system_prompt=FINAL_AGENT_PROMPT,
        user_prompt=prompt,
        result_key="final_plan",
        agent_name="Final Agent",
    )
    # Preserve backwards-compatible key used by older code paths.
    if "final_plan" in result:
        result["itinerary_summary"] = result["final_plan"]
    return result
