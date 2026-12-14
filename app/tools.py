"""Hotel booking tools — callable functions the agent can invoke via LLM function calling."""

import json
import uuid
from datetime import date, datetime
from pathlib import Path

# Load hotel data
_DATA_PATH = Path(__file__).parent / "knowledge" / "hotel_data.json"
with open(_DATA_PATH) as f:
    HOTEL_DATA = json.load(f)

# In-memory booking store (swap for a DB in production)
_bookings: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _has_date_conflict(room_id: str, check_in: date, check_out: date) -> bool:
    """Check if a room has any overlapping confirmed bookings for the given dates."""
    for booking in _bookings.values():
        if (booking["room_id"] == room_id
                and booking["status"] == "confirmed"):
            existing_ci = datetime.strptime(booking["check_in"], "%Y-%m-%d").date()
            existing_co = datetime.strptime(booking["check_out"], "%Y-%m-%d").date()
            # Overlap: new check-in < existing check-out AND new check-out > existing check-in
            if check_in < existing_co and check_out > existing_ci:
                return True
    return False


def search_rooms(check_in: str, check_out: str, guests: int = 2) -> str:
    """Search available rooms for the given dates and guest count."""
    try:
        ci = datetime.strptime(check_in, "%Y-%m-%d").date()
        co = datetime.strptime(check_out, "%Y-%m-%d").date()
    except ValueError:
        return json.dumps({"error": "Invalid date format. Use YYYY-MM-DD."})

    if ci >= co:
        return json.dumps({"error": "Check-out must be after check-in."})
    if ci < date.today():
        return json.dumps({"error": "Check-in date cannot be in the past."})

    nights = (co - ci).days
    results = []
    for room in HOTEL_DATA["rooms"]:
        if (room["available"]
                and room["max_guests"] >= guests
                and not _has_date_conflict(room["id"], ci, co)):
            results.append({
                "room_id": room["id"],
                "type": room["type"],
                "description": room["description"],
                "price_per_night": room["price_per_night"],
                "total_price": room["price_per_night"] * nights,
                "currency": room["currency"],
                "max_guests": room["max_guests"],
                "amenities": room["amenities"],
            })

    return json.dumps({
        "hotel": HOTEL_DATA["hotel"]["name"],
        "check_in": check_in,
        "check_out": check_out,
        "nights": nights,
        "guests": guests,
        "available_rooms": results,
    }, indent=2)


def book_room(
    room_type: str,
    check_in: str,
    check_out: str,
    guest_name: str,
    guest_email: str,
    guests: int = 1,
) -> str:
    """Create a booking for the specified room type and dates."""
    # Validate dates
    try:
        ci = datetime.strptime(check_in, "%Y-%m-%d").date()
        co = datetime.strptime(check_out, "%Y-%m-%d").date()
    except ValueError:
        return json.dumps({"error": "Invalid date format. Use YYYY-MM-DD."})

    if ci >= co:
        return json.dumps({"error": "Check-out date must be after check-in date."})
    if ci < date.today():
        return json.dumps({"error": "Check-in date cannot be in the past."})

    # Find matching room
    room = next(
        (r for r in HOTEL_DATA["rooms"]
         if r["type"].lower() == room_type.lower() and r["available"]),
        None,
    )
    if not room:
        return json.dumps({"error": f"Room type '{room_type}' is not available."})

    # Validate guest capacity
    if guests > room["max_guests"]:
        return json.dumps({
            "error": f"'{room['type']}' supports up to {room['max_guests']} guests, but {guests} requested."
        })

    # Check for date conflicts with existing bookings
    if _has_date_conflict(room["id"], ci, co):
        return json.dumps({
            "error": f"'{room['type']}' is already booked for the requested dates. Please choose different dates or another room type."
        })

    nights = (co - ci).days
    booking_id = f"BK-{uuid.uuid4().hex[:8].upper()}"

    booking = {
        "booking_id": booking_id,
        "room_id": room["id"],
        "room_type": room["type"],
        "guest_name": guest_name,
        "guest_email": guest_email,
        "guests": guests,
        "check_in": check_in,
        "check_out": check_out,
        "nights": nights,
        "price_per_night": room["price_per_night"],
        "total_price": room["price_per_night"] * nights,
        "currency": room["currency"],
        "status": "confirmed",
    }
    _bookings[booking_id] = booking

    return json.dumps({
        "message": "Booking confirmed!",
        "booking": booking,
    }, indent=2)


def get_booking(booking_id: str) -> str:
    """Retrieve details of an existing booking by its ID."""
    booking = _bookings.get(booking_id)
    if not booking:
        return json.dumps({"error": f"No booking found with ID '{booking_id}'."})
    return json.dumps(booking, indent=2)


def cancel_booking(booking_id: str) -> str:
    """Cancel an existing booking."""
    booking = _bookings.get(booking_id)
    if not booking:
        return json.dumps({"error": f"No booking found with ID '{booking_id}'."})

    booking["status"] = "cancelled"
    return json.dumps({
        "message": f"Booking {booking_id} has been cancelled.",
        "cancellation_policy": HOTEL_DATA["policies"][0]["content"],
    })


def get_hotel_info() -> str:
    """Return general hotel information — location, check-in/out times, contact."""
    return json.dumps(HOTEL_DATA["hotel"], indent=2)


def get_amenities() -> str:
    """List all hotel amenities and facilities."""
    return json.dumps(HOTEL_DATA["amenities"], indent=2)


def get_policy(topic: str) -> str:
    """Look up a specific hotel policy (cancellation, pets, children, parking, etc.)."""
    policy = next(
        (p for p in HOTEL_DATA["policies"] if topic.lower() in p["topic"].lower()),
        None,
    )
    if policy:
        return json.dumps(policy, indent=2)
    topics = [p["topic"] for p in HOTEL_DATA["policies"]]
    return json.dumps({"error": f"Policy not found. Available topics: {topics}"})


# ---------------------------------------------------------------------------
# OpenAI function-calling schemas
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_rooms",
            "description": "Search available hotel rooms for given dates and number of guests. Always call this before recommending rooms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "check_in": {"type": "string", "description": "Check-in date (YYYY-MM-DD)"},
                    "check_out": {"type": "string", "description": "Check-out date (YYYY-MM-DD)"},
                    "guests": {"type": "integer", "description": "Number of guests", "default": 2},
                },
                "required": ["check_in", "check_out"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_room",
            "description": "Create a confirmed booking for a specific room type and dates. Collect guest name and email before calling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_type": {"type": "string", "description": "Room type (e.g. 'Deluxe Room', 'Superior Suite')"},
                    "check_in": {"type": "string", "description": "Check-in date (YYYY-MM-DD)"},
                    "check_out": {"type": "string", "description": "Check-out date (YYYY-MM-DD)"},
                    "guest_name": {"type": "string", "description": "Full name of the primary guest"},
                    "guest_email": {"type": "string", "description": "Email address for booking confirmation"},
                    "guests": {"type": "integer", "description": "Number of guests", "default": 1},
                },
                "required": ["room_type", "check_in", "check_out", "guest_name", "guest_email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_booking",
            "description": "Retrieve details of an existing booking using its booking ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "The booking ID (e.g. BK-A1B2C3D4)"},
                },
                "required": ["booking_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": "Cancel an existing booking. Inform the guest about the cancellation policy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "The booking ID to cancel"},
                },
                "required": ["booking_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hotel_info",
            "description": "Get general hotel information including location, check-in/out times, and contact details.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_amenities",
            "description": "List all hotel amenities and facilities (spa, pool, restaurant, etc.).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_policy",
            "description": "Look up a specific hotel policy. Topics: cancellation, pets, children, parking, early_checkin, late_checkout, smoking, payment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Policy topic to look up"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the hotel knowledge base for answers to guest questions about facilities, services, dining, events, accessibility, etc. Use when no other tool directly answers the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The guest's question or topic to search for"},
                },
                "required": ["query"],
            },
        },
    },
]

# Map function names to callables
TOOL_MAP = {
    "search_rooms": search_rooms,
    "book_room": book_room,
    "get_booking": get_booking,
    "cancel_booking": cancel_booking,
    "get_hotel_info": get_hotel_info,
    "get_amenities": get_amenities,
    "get_policy": get_policy,
    # search_knowledge_base is handled separately via RAG
}
