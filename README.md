# ✈️ AI Travel Planning System

A multi-agent travel planner built with **LangGraph**, **Groq**, **Tavily**, and **Streamlit**. You describe a trip in plain English, and five specialised agents work in sequence to search flights, trains, and hotels, build a day-by-day itinerary, and produce a final travel plan — all rendered live in a Streamlit UI and downloadable as a PDF.

---

## ✨ Features

- **Multi-agent pipeline** orchestrated as a LangGraph state machine
- **Flight search** via QRAIL, with an AviationStack fallback
- **Train search** via QRAIL, with a Tavily web-search fallback
- **Hotel recommendations** using live Tavily web search
- **AI-generated itinerary** and a polished final travel plan (Groq LLM)
- **Live agent progress** in the UI with per-agent status cards
- **Automatic PDF export** saved to `travel_plans/` and available for download
- **Session memory** per user via a LangGraph checkpointer (`thread_id`)

---

## 🧭 Architecture

```
                 ┌──────────────────────────────┐
                 │        User Query            │
                 └──────────────┬───────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │   1. Flight Agent     │  QRAIL → AviationStack
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │   2. Train Agent      │  QRAIL → Tavily
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │   3. Hotel Agent      │  Tavily Search
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │   4. Itinerary Agent  │  Groq LLM
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │   5. Final Agent      │  Groq LLM
                    └───────────┬───────────┘
                                ▼
                     Final Travel Plan + PDF
```

The graph is a linear pipeline (`START → flight → train → hotel → itinerary → final → END`) defined in `main.py` with a shared `TravelState`.

### Shared state (`TravelState`)

| Field            | Description                                  |
| ---------------- | -------------------------------------------- |
| `messages`       | Conversation / agent messages                |
| `user_query`     | Original trip request                        |
| `flight_results` | Formatted flight data                        |
| `train_results`  | Formatted train data                         |
| `hotel_results`  | Hotel search results                         |
| `itinerary`      | LLM-generated itinerary                      |
| `llm_calls`      | Running count of LLM invocations             |

---

## 📁 Project Structure

```
AI Travel Planning System/
├── main.py                  # LangGraph graph, agents, LLM setup, CLI entry point
├── frontend.py              # Streamlit UI (hero, live pipeline, PDF export)
├── tools/
│   ├── config.py            # Reads .env or Streamlit secrets
│   ├── qrail_tool.py        # QRAIL flight/train API + fallbacks
│   ├── flight_tool.py       # Re-exports search_flights
│   ├── train_tool.py        # Re-exports search_trains
│   └── tavily_tool.py       # Tavily web search wrapper
├── tests/
│   └── test_qrail_tool.py   # Smoke tests for flight/train tools
├── travel_plans/            # Generated PDF/Markdown plans
├── .streamlit/
│   └── secrets.toml.example # Template for local / Cloud secrets
├── requirements.txt
└── .env                     # Local secrets (git-ignored)
```

---

## 🚀 Getting Started

### 1. Prerequisites

- **Python 3.13+** (recommended)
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
> On Streamlit Cloud, add the same values under **Manage app → Settings → Secrets**
> (e.g. `GROQ_API_KEY = "gsk_..."`). Every value must be wrapped in quotes.
>
> Set the app's **Main file path** to `frontend.py`. If it points at
> `main.py`, the app detects Streamlit and renders the UI automatically.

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

| Variable                | Required | Description                                        |
| ----------------------- | :------: | -------------------------------------------------- |
| `GROQ_API_KEY`          |    ✅    | Groq API key (must start with `gsk_`)              |
| `GROQ_MODEL`            |    ❌    | Groq model name (default `openai/gpt-oss-20b`)     |
| `TAVILY_API_KEY`        |    ✅    | Tavily search key — hotels and train fallback      |
| `QRAIL_API_KEY`         |    ❌    | QRAIL key for live flight/train search             |
| `AVIATIONSTACK_API_KEY` |    ❌    | AviationStack key (flight fallback)                |
| `AVIATION_API_KEY`      |    ❌    | Alias for `AVIATIONSTACK_API_KEY`                  |

---

## 🖥️ Using the App

1. Enter a **User ID** in the sidebar (keeps session history per user).
2. Describe your trip, e.g.:
   - `Plan a complete 7-day Japan trip including flights, hotels and sightseeing under ₹2 lakhs`
   - `Dubai weekend trip`
   - `Bali backpacking 10 days`
3. Click **🚀 Generate My Travel Plan**.
4. Watch each agent complete live, then review the final plan.
5. Download the generated **PDF** — it is also auto-saved to `travel_plans/`.

---

## 🧠 How Each Agent Works

| Agent             | Source / Logic                                                    |
| ----------------- | ----------------------------------------------------------------- |
| **Flight Agent**  | `search_flights()` → QRAIL endpoints, then AviationStack fallback |
| **Train Agent**   | `search_trains()` → QRAIL endpoints, then Tavily search fallback  |
| **Hotel Agent**   | `tavily_search("Best hotels for ...")`                            |
| **Itinerary Agent** | Groq LLM combines query + flights + trains + hotels             |
| **Final Agent**   | Groq LLM turns everything into the final response                 |

`tools/qrail_tool.py` probes several base URLs and endpoint shapes, normalises loosely-shaped JSON, and gracefully degrades to fallbacks when a key is missing or the API returns no data.

---

## 🧪 Tests

```bash
pytest -q
```

The tests in `tests/test_qrail_tool.py` verify that `search_flights` and `search_trains` always return a non-empty, human-readable string — including when the QRAIL key is missing (fallback path).

---

## 📦 Tech Stack

- **Orchestration:** LangGraph (`StateGraph`, `MemorySaver`)
- **LLM:** Groq via `langchain-groq`
- **Search:** Tavily API
- **Transport data:** QRAIL API, AviationStack (fallback)
- **UI:** Streamlit
- **PDF:** ReportLab

---

## 📝 Notes & Limitations

- The compiled graph uses an **in-memory `MemorySaver`** checkpointer, so memory resets when the process restarts. The optional PostgreSQL checkpointer (`langgraph-checkpoint-postgres`) is a dependency but not currently wired in.
- Flight/train results depend on provider keys and licensing; without them the app falls back to web search or returns a clear message.
- Generated content can be incomplete or inaccurate — always verify prices, schedules, and bookings with the provider.

---

## 🤝 Contributing

1. Fork the repo and create a feature branch.
2. Make your changes and run `pytest -q`.
3. Open a pull request describing the change.

---

## 📄 License

No license file is included in this repository. All rights reserved by the author unless stated otherwise.
