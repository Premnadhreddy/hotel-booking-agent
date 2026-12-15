"""CLI demo — chat with the hotel booking agent in your terminal."""

from app.agent import HotelAgent


def main():
    agent = HotelAgent()
    session_id = "cli-demo"

    print("=" * 60)
    print("  The Grand Horizon Resort & Spa — AI Concierge")
    print("  Type 'quit' to exit, 'reset' to clear history")
    print("=" * 60)
    print()

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("\nThank you for choosing The Grand Horizon. Goodbye!")
            break
        if user_input.lower() == "reset":
            agent.reset_session(session_id)
            print("Session cleared.\n")
            continue

        result = agent.chat(user_input, session_id=session_id)

        if result["tool_calls_made"]:
            tools_used = ", ".join(result["tool_calls_made"])
            print(f"  [Tools used: {tools_used}]")

        print(f"\nConcierge: {result['reply']}\n")


if __name__ == "__main__":
    main()
