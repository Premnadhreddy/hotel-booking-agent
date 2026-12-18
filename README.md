# 🏨 Hotel Booking AI Agent

An AI-powered hotel concierge agent that handles guest conversations, room searches, and bookings through natural language. Built with **Anthropic Claude function calling**, a **TF-IDF knowledge retrieval pipeline**, **conversation memory**, and a **FastAPI + chat UI** stack.

> Inspired by real-world AI agent systems used in the hospitality industry.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Chat Frontend                        │
│              (HTML/CSS/JS — WebSocket-ready)              │
└──────────────────────┬──────────────────────────────────┘
                       │  POST /api/chat
┌──────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend                         │
│                    (app/main.py)                          │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                   Agent Engine                           │
│               (Agentic Tool-Calling Loop)                │
│                                                          │
│  User message                                            │
│       ↓                                                  │
│  LLM decides → tool_calls? ──yes──→ Execute tools        │
│       ↓ no                              ↓                │
│  Return response              Feed results back to LLM   │
│                                    (loop until done)     │
└──────┬──────────────┬────────────────┬──────────────────┘
       │              │                │
  ┌────▼────┐   ┌─────▼─────┐   ┌─────▼──────┐
  │  Tools  │   │    RAG    │   │  Memory    │
  │         │   │ Pipeline  │   │  Store     │
  │ search  │   │           │   │            │
  │ book    │   │ TF-IDF →  │   │ Per-session│
  │ cancel  │   │ Score  →  │   │ sliding    │
  │ policy  │   │ Top-K     │   │ window     │
  │ amenity │   │           │   │            │
  └─────────┘   └───────────┘   └────────────┘
```

## Features

- **Multi-step tool calling** — The agent autonomously chains multiple tools in a single conversation turn (e.g., search rooms → compare options → book).
- **8 callable tools** — `search_rooms`, `book_room`, `get_booking`, `cancel_booking`, `get_hotel_info`, `get_amenities`, `get_policy`, `search_knowledge_base`.
- **Date-aware availability** — Booking system tracks reservations and prevents double-booking via date overlap detection.
- **Input validation** — Date validation, guest capacity enforcement, and past-date rejection on both search and booking.
- **RAG pipeline** — TF-IDF keyword retrieval over hotel knowledge (FAQs, policies, amenities, room details). No external API or vector DB needed — zero-dependency retrieval.
- **Conversation memory** — Per-session chat history with a sliding window, so multi-turn booking flows work naturally.
- **FastAPI backend** — Clean REST API with Pydantic validation.
- **Chat UI** — Responsive dark-themed frontend with typing indicators, suggestion chips, and tool-call badges.
- **CLI demo** — Terminal-based chat for quick testing.

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Premnadhreddy/hotel-booking-agent.git
cd hotel-booking-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API key
cp .env.example .env
# Edit .env and add your Anthropic API key

# 4a. Run the web app
python -m uvicorn app.main:app --reload
# Open http://localhost:8000

# 4b. Or run the CLI demo
python demo.py
```

## Example Conversations

**Room search + booking flow:**
```
You: I'm looking for a room for 2 guests, Jan 15–18.
Agent: [calls search_rooms] Here are the available options...

You: Book the Superior Suite. Name: Rahul Sharma, email: rahul@example.com
Agent: [calls book_room] Your booking is confirmed! Booking ID: BK-A3F2C1D8...
```

**Policy + knowledge base query:**
```
You: Can I bring my dog?
Agent: [calls get_policy] Yes! We welcome pets in our Deluxe rooms...

You: What time does the spa close?
Agent: [calls search_knowledge_base] The Lakeside Spa is open 9 AM to 9 PM...
```

## Demo

![Chat Demo](demo.png)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Anthropic Claude (tool use / function calling) |
| Backend | FastAPI + Pydantic |
| RAG | TF-IDF keyword retrieval (zero-dependency) |
| Frontend | Vanilla HTML/CSS/JS |
| Memory | In-memory sliding window (per session) |

## Project Structure

```
hotel-booking-agent/
├── app/
│   ├── agent.py          # Core agentic loop with multi-step tool calling
│   ├── tools.py          # Hotel tool implementations + function schemas
│   ├── rag.py            # RAG pipeline — TF-IDF keyword retrieval
│   ├── memory.py         # Conversation memory with sliding window
│   ├── models.py         # Pydantic request/response models
│   ├── main.py           # FastAPI application
│   └── knowledge/
│       └── hotel_data.json  # Hotel knowledge base
├── frontend/
│   └── index.html        # Chat UI
├── demo.py               # CLI demo
├── requirements.txt
└── .env.example
```

## What I Learned

- Designing **agentic loops** where the LLM autonomously decides which tools to call and when to stop.
- Implementing **Anthropic Claude tool use** with structured JSON schemas and multi-turn tool result handling.
- Building a **lightweight RAG pipeline** from scratch — chunking, TF-IDF scoring, and ranked retrieval without heavy frameworks.
- Managing **conversation memory** with a sliding window to stay within context limits while preserving multi-turn coherence.
- Implementing **date-aware inventory management** with overlap detection to prevent double-bookings.

## Future Improvements

- [ ] Swap in-memory store for PostgreSQL for persistent bookings and conversation logs
- [ ] Add embedding-based semantic retrieval (e.g., Chroma + text-embedding-3-small) for larger knowledge bases
- [ ] Implement streaming responses via Server-Sent Events
- [ ] Add WhatsApp/Telegram integration for real guest channels
- [ ] Deploy on Railway/Render with Docker

---

Built by [Akkala Premnadh Reddy](https://github.com/Premnadhreddy) · IIT Kharagpur
