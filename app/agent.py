"""Core agent engine — agentic loop with multi-step tool calling.

The agent receives a guest message, reasons about which tools to invoke,
executes them, feeds results back to the LLM, and loops until the LLM
produces a final text response (no more tool calls). This handles
multi-step workflows like: search rooms → ask for details → book.
"""

import json
import os
import logging
from openai import OpenAI
from dotenv import load_dotenv

from .tools import TOOL_SCHEMAS, TOOL_MAP
from .rag import HotelKnowledgeBase
from .memory import MemoryStore

load_dotenv()
logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 10  # Safety limit on consecutive tool-call loops


class HotelAgent:
    """Multi-step hotel booking agent with tool calling, RAG, and memory."""

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.memory = MemoryStore()
        self.knowledge_base = HotelKnowledgeBase(self.client)
        logger.info("HotelAgent initialized — model=%s", self.model)

    def chat(self, message: str, session_id: str = "default") -> dict:
        """Process a guest message and return the agent's response.

        Returns:
            dict with keys: reply (str), tool_calls_made (list[str])
        """
        session = self.memory.get(session_id)
        session.add_message("user", message)
        tool_calls_made: list[str] = []

        for _ in range(MAX_TOOL_ROUNDS):
            # Call the LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=session.get_messages(),
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
            assistant_msg = response.choices[0].message

            # If no tool calls, we have the final response
            if not assistant_msg.tool_calls:
                reply = assistant_msg.content or ""
                session.add_message("assistant", reply)
                return {"reply": reply, "tool_calls_made": tool_calls_made}

            # Process each tool call
            # Store the full assistant message (with tool_calls) in memory
            session.add_tool_call(assistant_msg.model_dump())

            for tool_call in assistant_msg.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)
                tool_calls_made.append(fn_name)

                logger.info("Tool call: %s(%s)", fn_name, fn_args)

                # Route to the right handler
                if fn_name == "search_knowledge_base":
                    result = self.knowledge_base.search(fn_args["query"])
                elif fn_name in TOOL_MAP:
                    result = TOOL_MAP[fn_name](**fn_args)
                else:
                    result = json.dumps({"error": f"Unknown tool: {fn_name}"})

                session.add_tool_result(tool_call.id, fn_name, result)

        # Safety: if we hit the loop limit, return whatever we have
        return {
            "reply": "I apologize, but I'm having trouble processing your request. Could you try rephrasing it?",
            "tool_calls_made": tool_calls_made,
        }

    def reset_session(self, session_id: str = "default"):
        """Clear conversation history for a session."""
        self.memory.clear(session_id)
