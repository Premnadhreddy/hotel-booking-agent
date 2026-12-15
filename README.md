# 🏨 Hotel Booking AI Agent

An AI-powered hotel concierge agent that handles guest conversations, room searches, and bookings through natural language. Built with **OpenAI function calling**, a **RAG knowledge base**, **conversation memory**, and a **FastAPI + chat UI** stack.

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
  │ book    │   │ Embed →   │   │ Per-session│
  │ cancel  │   │ Cosine →  │   │ sliding    │
  │ policy  │   │ Top-K     │   │ window     │
  │ amenity │   │           │   │            │
  └─────────┘   └───────────┘   └────────────┘
```

## Features

- **Multi-step tool calling** — The agent autonomously chains multiple tools in a single conversation turn (e.g., search rooms → compare options → book).
- **7 callable tools** — `search_rooms`, `book_room`, `get_booking`, `cancel_booking`, `get_hotel_info`, `get_amenities`, `get_policy`.
- **RAG pipeline** — Embeds hotel knowledge (FAQs, policies, amenities, room details) using `text-embedding-3-small` and retrieves relevant context via cosine similarity. No external vector DB needed.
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
# Edit .env and add your OpenAI API key

# 4a. Run the web app
uvicorn app.main:app --reload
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

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | OpenAI GPT-4o-mini (function calling) |
| Embeddings | text-embedding-3-small |
| Backend | FastAPI + Pydantic |
| RAG | NumPy cosine similarity (zero-dependency vector search) |
| Frontend | Vanilla HTML/CSS/JS |
| Memory | In-memory sliding window (per session) |

## Project Structure

```
hotel-booking-agent/
├── app/
│   ├── agent.py          # Core agentic loop with multi-step tool calling
│   ├── tools.py          # Hotel tool implementations + OpenAI function schemas
│   ├── rag.py            # RAG pipeline — embedding + cosine retrieval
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
- Implementing **OpenAI function calling** with structured JSON schemas and multi-turn tool result handling.
- Building a **lightweight RAG pipeline** from scratch — chunking, embedding, and cosine similarity retrieval without heavy frameworks.
- Managing **conversation memory** with a sliding window to stay within context limits while preserving multi-turn coherence.

## Future Improvements

- [ ] Swap in-memory store for PostgreSQL for persistent bookings
- [ ] Add real-time availability calendar with date conflict detection
- [ ] Implement streaming responses via Server-Sent Events
- [ ] Add WhatsApp/Telegram integration for real guest channels
- [ ] Deploy on Railway/Render with Docker

---

Built by [Akkala Premnadh Reddy](https://github.com/Premnadhreddy) · IIT Kharagpur
