"""Conversation memory — maintains per-session chat history with a sliding window.

Keeps the system prompt plus the last N turns so the agent can handle multi-turn
conversations without exceeding context limits.
"""

from dataclasses import dataclass, field

SYSTEM_PROMPT = """You are a friendly, professional AI concierge for The Grand Horizon Resort & Spa in Udaipur, India.

Your responsibilities:
1. Help guests search for available rooms and make bookings.
2. Answer questions about hotel amenities, policies, dining, and local attractions.
3. Manage existing bookings (retrieve details, cancel).
4. Provide a warm, hospitable experience — you represent a luxury hotel.

Guidelines:
- Always search for room availability before recommending rooms.
- Collect the guest's name and email before confirming a booking.
- When quoting prices, always mention the currency (INR).
- If you're unsure about something, use the knowledge base search tool.
- Keep responses concise but warm. Use light formatting for readability.
- If a guest asks something outside hotel scope, politely redirect.
"""

MAX_HISTORY_TURNS = 20  # Keep last N messages (excluding system prompt)


@dataclass
class SessionMemory:
    """Stores conversation history for one session."""
    messages: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.messages:
            self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def add_message(self, role: str, content: str, **kwargs):
        msg = {"role": role, "content": content, **kwargs}
        self.messages.append(msg)
        self._trim()

    def add_tool_call(self, assistant_message: dict):
        """Add an assistant message that contains tool_calls."""
        self.messages.append(assistant_message)
        self._trim()

    def add_tool_result(self, tool_call_id: str, name: str, content: str):
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        })

    def get_messages(self) -> list[dict]:
        return self.messages

    def _trim(self):
        """Keep system prompt + last MAX_HISTORY_TURNS messages."""
        if len(self.messages) > MAX_HISTORY_TURNS + 1:
            self.messages = [self.messages[0]] + self.messages[-(MAX_HISTORY_TURNS):]


class MemoryStore:
    """Manages multiple session memories."""

    def __init__(self):
        self._sessions: dict[str, SessionMemory] = {}

    def get(self, session_id: str) -> SessionMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory()
        return self._sessions[session_id]

    def clear(self, session_id: str):
        self._sessions.pop(session_id, None)
