# ✈️ AI Travel Planning System

A multi-agent travel planner built with **LangGraph**, **LangChain**, **Groq**, **Tavily**, and **Streamlit**. You describe a trip in plain English, and five specialized AI agents collaborate through shared state to search flights, trains, and hotels, build a day-by-day itinerary, and produce a final travel plan — rendered live in the Streamlit UI and downloadable as a PDF.

---

## ✨ Features

- **Genuine multi-agent workflow** orchestrated with LangGraph `StateGraph`
- **Specialized agents** with clear roles, system prompts, and structured outputs
- **Tool-calling agents** for Flight/Train/Hotel (LLM decides when/how to call tools)
- **Flight search** via QRAIL, with AviationStack fallback
- **Train search** via QRAIL, with Tavily web-search fallback
- **Hotel recommendations** using live Tavily web search
- **AI-generated itinerary** and final synthesized travel plan (Groq LLM)
- **Shared TravelState** passed across agents (messages, results, trace, counters)
- **Conditional routing** and graceful error handling
- **Checkpoint memory** per user/thread using `MemorySaver` (`thread_id`)
- **Live agent progress** in the Streamlit UI
- **Automatic PDF export** saved to `travel_plans/` and available for download

---

## 🧭 Multi-Agent Architecture

```text
User Query (Streamlit / CLI)
        |
        v
LangGraph StateGraph (TravelState + MemorySaver checkpointer)
        |
        v
[Flight Agent] --LLM tool-calling--> search_flights tool
        |                              (QRAIL -> AviationStack fallback)
        | conditional edge
        v
[Train Agent]  --LLM tool-calling--> search_trains tool
        |                              (QRAIL -> Tavily fallback)
        | conditional edge
        v
[Hotel Agent]  --LLM tool-calling--> search_hotels tool
        |                              (Tavily)
        | conditional edge
        v
[Itinerary Planning Agent] --LLM reasoning--> day-wise itinerary
        | conditional edge
        v
[Final Response Agent] --LLM synthesis--> final travel plan
        |
        v
Streamlit live status + Final plan + PDF download/save
```

### How this is agentic

- Flight/Train/Hotel agents are **LLM-driven tool-calling agents** (not plain function calls).
- Each has a **system prompt**, reads the user request, decides the tool query, receives tool output, and writes a structured result to shared state.
- Itinerary and Final agents use **LLM reasoning** to synthesize prior agent outputs.
- The graph uses **conditional edges** so the workflow can route safely.

---

## 🤖 Agents

| Agent | Responsibility | Tool(s) | Output |
|---|---|---|---|
| **Flight Agent** | Understands flight needs, decides when to search, summarizes flight options | `search_flights` | `flight_results` |
| **Train Agent** | Understands train needs, decides when to search, summarizes train options | `search_trains` | `train_results` |
| **Hotel Agent** | Understands destination/budget/stay needs, searches and summarizes hotels | `search_hotels` | `hotel_results` |
| **Itinerary Planning Agent** | Builds a practical day-wise itinerary from all available results | None (LLM reasoning) | `itinerary` |
| **Final Response Agent** | Combines all agent outputs into a clear final travel plan | None (LLM synthesis) | `final_plan` |

Agent implementations live in the `agents/` package. Shared tool-calling/LLM logic is in `agents/common.py`.

---

## 🧰 Tools (existing integrations preserved)

LangChain tools are defined in `tools/agent_tools.py` as wrappers over the existing implementations:

- `search_flights` → `tools/qrail_tool.search_flights()` (QRAIL, then AviationStack fallback)
- `search_trains` → `tools/qrail_tool.search_trains()` (QRAIL, then Tavily/web fallback)
- `search_hotels` → `tools/tavily_tool.tavily_search()` (Tavily)

This keeps the existing API integrations and fallback behavior intact.

---

## 🗂️ Shared State (`TravelState`)

Defined in `agents/state.py`:

| Field | Description |
|---|---|
| `messages` | Conversation/agent messages (append-only) |
| `user_query` | Original user travel request |
| `flight_results` | Flight agent output |
| `train_results` | Train agent output |
| `hotel_results` | Hotel agent output |
| `itinerary` | Itinerary agent output |
| `final_plan` | Final synthesized travel plan |
| `llm_calls` | Total LLM calls across agents |
| `agent_trace` | Per-agent execution trace/status |

---

## 📁 Project Structure

```text
AI Travel Planning System/
├── main.py                  # LangGraph workflow, routing, app export, CLI entry point
├── frontend.py              # Streamlit UI (unchanged UX) + PDF generation/download
├── agents/
│   ├── __init__.py
│   ├── state.py             # Shared TravelState
│   ├── common.py            # LLM config, tool-calling loop, agent helpers
│   ├── flight_agent.py      # Flight agent (tool-calling)
│   ├── train_agent.py       # Train agent (tool-calling)
│   ├── hotel_agent.py       # Hotel agent (tool-calling)
│   ├── itinerary_agent.py   # Itinerary planning agent (LLM reasoning)
│   └── final_agent.py       # Final response agent (LLM synthesis)
├── tools/
│   ├── config.py            # Reads .env or Streamlit secrets
│   ├── agent_tools.py       # LangChain tool wrappers for agents
│   ├── qrail_tool.py        # QRAIL flight/train API + fallbacks
│   └── tavily_tool.py       # Tavily web search wrapper
├── tests/
│   ├── test_qrail_tool.py   # Tool/fallback tests
│   ├── test_agents.py       # Agent unit tests (fake LLM/tool calls)
│   └── test_workflow.py     # LangGraph workflow tests
├── travel_plans/            # Generated PDF/Markdown plans
├── .streamlit/
│   └── secrets.toml.example # Template for local / Cloud secrets
├── requirements.txt
└── .env                     # Local secrets (git-ignored)
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.13+ (recommended)
- API keys for the services below

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
# Required — Groq LLM (https://console.groq.com)
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-20b

# Required — Tavily web search (https://www.tavily.com)
TAVILY_API_KEY=tvly-your_key_here

# Optional — flight/train provider (https://api.qrail.io)
QRAIL_API_KEY=your_qrail_key_here

# Optional — AviationStack flight fallback (https://aviationstack.com)
AVIATIONSTACK_API_KEY=your_aviationstack_key_here
```

> `AVIATION_API_KEY` is also accepted as an alias for `AVIATIONSTACK_API_KEY`.
>
> On Streamlit Cloud, add the same values under **Manage app → Settings → Secrets**.
> Every value must be wrapped in quotes.
>
> Set the app's **Main file path** to `frontend.py`. If it points at `main.py`, the app detects Streamlit and renders the UI automatically.

**Never commit your `.env` file.** It is already excluded via `.gitignore`.

### 5. Run the app

**Streamlit UI (recommended):**

```bash
streamlit run frontend.py
```

**Command-line interface:**

```bash
python main.py
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|---|:---:|---|
| `GROQ_API_KEY` | ✅ | Groq API key (must start with `gsk_`) |
| `GROQ_MODEL` | ❌ | Groq model name (default `openai/gpt-oss-20b`) |
| `TAVILY_API_KEY` | ✅ | Tavily search key (hotels + train fallback) |
| `QRAIL_API_KEY` | ❌ | QRAIL key for live flight/train search |
| `AVIATIONSTACK_API_KEY` | ❌ | AviationStack key (flight fallback) |
| `AVIATION_API_KEY` | ❌ | Alias for `AVIATIONSTACK_API_KEY` |

---

## 🖥️ Using the App

1. Enter a **User ID** in the sidebar (used as the LangGraph thread/session ID).
2. Describe your trip (destination, dates, budget, preferences).
3. Click **🚀 Generate My Travel Plan**.
4. Watch each agent run live.
5. Review the final plan and download the auto-saved PDF.

---

## 🧪 Tests

Run all tests:

```bash
pytest -q
```

Current tests cover:
- Existing QRAIL/flight/train fallback behavior (`tests/test_qrail_tool.py`)
- Individual agent logic/helpers with fake LLMs and patched tools (`tests/test_agents.py`)
- LangGraph workflow compilation and end-to-end execution with fake agents (`tests/test_workflow.py`)
- Missing-LLM/config error handling paths

---

## 📦 Tech Stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges, `MemorySaver`)
- **Agent framework/tools:** LangChain tool calling + message/state primitives
- **LLM:** Groq via `langchain-groq`
- **Search:** Tavily API
- **Transport data:** QRAIL API, AviationStack (fallback)
- **UI:** Streamlit
- **PDF:** ReportLab

---

## 📝 Notes & Limitations

- The graph uses an in-memory `MemorySaver` checkpointer, so memory resets when the process restarts.
- Flight/train results depend on provider keys and live API availability; the system falls back gracefully when possible.
- LLM-generated content can be incomplete or inaccurate — verify prices, schedules, and bookings before travel.
- The existing Streamlit UI, PDF generation/download, and environment-variable based secret handling are preserved.

---

## 📄 License

No license file is included in this repository. All rights reserved by the author unless stated otherwise.
