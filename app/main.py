"""FastAPI backend — serves the chat API and the frontend."""

import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .agent import HotelAgent
from .models import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Hotel Booking Agent API",
    description="AI-powered hotel concierge with multi-step tool calling, RAG, and conversation memory.",
    version="1.0.0",
)

agent = HotelAgent()

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the hotel booking agent."""
    result = agent.chat(request.message, session_id=request.session_id)
    return ChatResponse(
        reply=result["reply"],
        session_id=request.session_id,
        tool_calls_made=result["tool_calls_made"],
    )


@app.post("/api/reset")
async def reset_session(session_id: str = "default"):
    """Clear conversation history for a session."""
    agent.reset_session(session_id)
    return {"message": "Session cleared."}


@app.get("/api/health")
async def health():
    return {"status": "ok", "model": agent.model}


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
