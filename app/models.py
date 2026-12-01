"""Pydantic models for the hotel booking agent."""

from pydantic import BaseModel, Field
from datetime import date


class GuestDetails(BaseModel):
    name: str
    email: str
    phone: str


class BookingRequest(BaseModel):
    room_type: str
    check_in: date
    check_out: date
    guests: int = Field(ge=1, le=4)
    guest_details: GuestDetails | None = None


class BookingConfirmation(BaseModel):
    booking_id: str
    room_id: str
    room_type: str
    check_in: date
    check_out: date
    nights: int
    total_price: float
    currency: str = "INR"
    status: str = "confirmed"


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    tool_calls_made: list[str] = []
