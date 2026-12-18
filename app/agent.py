"""Core agent engine — agentic loop with multi-step tool calling using Anthropic Claude."""

import json
import os
import logging
import anthropic
from dotenv import load_dotenv

from .tools import TOOL_SCHEMAS, TOOL_MAP
from .rag import HotelKnowledgeBase
from .memory import MemoryStore, SYSTEM_PROMPT

load_dotenv()
logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 10


def _convert_tools():
    tools = []
    for t in TOOL_SCHEMAS:
        f = t["function"]
        tools.append({
            "name": f["name"],
            "description": f["description"],
            "input_schema": f["parameters"],
        })
    return tools


ANTHROPIC_TOOLS = _convert_tools()


class HotelAgent:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-haiku-5-5"
        self.memory = MemoryStore()
        self.knowledge_base = HotelKnowledgeBase()
        logger.info("HotelAgent initialized — model=%s", self.model)

    def chat(self, message: str, session_id: str = "default") -> dict:
        session = self.memory.get(session_id)
        session.add_message("user", message)
        tool_calls_made: list[str] = []
        messages = [m for m in session.get_messages() if m["role"] != "system"]

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=ANTHROPIC_TOOLS,
                messages=messages,
            )

            if response.stop_reason == "tool_use":
                assistant_content = response.content
                messages.append({"role": "assistant", "content": assistant_content})
                tool_results = []
                for block in assistant_content:
                    if block.type == "tool_use":
                        fn_name = block.name
                        fn_args = block.input
                        tool_calls_made.append(fn_name)
                        logger.info("Tool call: %s(%s)", fn_name, fn_args)
                        if fn_name == "search_knowledge_base":
                            result = self.knowledge_base.search(fn_args["query"])
                        elif fn_name in TOOL_MAP:
                            result = TOOL_MAP[fn_name](**fn_args)
                        else:
                            result = json.dumps({"error": f"Unknown tool: {fn_name}"})
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        })
                messages.append({"role": "user", "content": tool_results})
            else:
                reply = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        reply += block.text
                session.add_message("assistant", reply)
                return {"reply": reply, "tool_calls_made": tool_calls_made}

        return {
            "reply": "I apologize, but I'm having trouble processing your request.",
            "tool_calls_made": tool_calls_made,
        }

    def reset_session(self, session_id: str = "default"):
        self.memory.clear(session_id)
