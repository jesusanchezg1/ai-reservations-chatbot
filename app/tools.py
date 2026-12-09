"""Tools the assistant can call, with strict validation before anything runs.

A model can produce tool arguments that are wrong or incomplete, so every call
is checked here with pydantic first. A bad call is returned to the model as an
error result and never executed.
"""
from __future__ import annotations

import json
from datetime import date, time
from typing import Annotated, Callable

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .business import BookingError, Reservations

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Phone = Annotated[str, StringConstraints(strip_whitespace=True, min_length=7, max_length=25, pattern=r"^[0-9+()\-. ]+$")]


class CheckAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    party_size: int = Field(ge=1, le=50)


class CreateReservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ShortText
    phone: Phone
    date: date
    time: time
    party_size: int = Field(ge=1, le=50)
    notes: Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)] = ""


class SaveCateringRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ShortText
    contact: ShortText
    event_date: date
    guests: int = Field(ge=1, le=2000)
    details: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


# Ollama / OpenAI-style function tools.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": (
                "Return the reservation times still open on a date for a party size. "
                "Always call this before offering or booking a time; never guess availability."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD, in the restaurant's time zone."},
                    "party_size": {"type": "integer", "description": "Number of guests."},
                },
                "required": ["date", "party_size"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_reservation",
            "description": (
                "Book a table. Only call this after the guest has explicitly confirmed the summary "
                "(name, phone, date, time, party size). Returns a confirmation code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Guest's name for the reservation."},
                    "phone": {"type": "string", "description": "Guest's phone number."},
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD."},
                    "time": {"type": "string", "description": "Start time in 24-hour HH:MM, one of the times check_availability returned."},
                    "party_size": {"type": "integer", "description": "Number of guests."},
                    "notes": {"type": "string", "description": "Optional: occasion, high chair, accessibility, allergies."},
                },
                "required": ["name", "phone", "date", "time", "party_size"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_catering_request",
            "description": (
                "Send a catering or private-event request (11+ guests) to the events team, who reply "
                "within one business day. Call it once the guest has given all fields and agreed to send it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Contact name."},
                    "contact": {"type": "string", "description": "Phone number or email to reply to."},
                    "event_date": {"type": "string", "description": "Event date in YYYY-MM-DD."},
                    "guests": {"type": "integer", "description": "Approximate number of guests."},
                    "details": {"type": "string", "description": "Type of event, location, food preferences, budget."},
                },
                "required": ["name", "contact", "event_date", "guests", "details"],
            },
        },
    },
]

# Short status lines the chat widget shows while a tool runs.
TOOL_STATUS = {
    "check_availability": {"en": "Checking availability…", "es": "Revisando disponibilidad…"},
    "create_reservation": {"en": "Booking your table…", "es": "Reservando tu mesa…"},
    "save_catering_request": {"en": "Sending your request…", "es": "Enviando tu solicitud…"},
}


def run_tool(reservations: Reservations, name: str, raw_input: object) -> tuple[str, bool]:
    """Validate and run one tool call. Returns (result JSON, is_error)."""
    handlers: dict[str, tuple[type[BaseModel], Callable[[BaseModel], dict]]] = {
        "check_availability": (
            CheckAvailability,
            lambda a: {"date": a.date.isoformat(), "party_size": a.party_size,
                       "available_times": reservations.available_slots(a.date, a.party_size)},
        ),
        "create_reservation": (
            CreateReservation,
            lambda a: reservations.book(a.name, a.phone, a.date, a.time, a.party_size, a.notes),
        ),
        "save_catering_request": (
            SaveCateringRequest,
            lambda a: reservations.save_catering(a.name, a.contact, a.event_date, a.guests, a.details),
        ),
    }
    if name not in handlers:
        return json.dumps({"error": f"Unknown tool {name!r}."}), True
    model, handler = handlers[name]
    if isinstance(raw_input, str):
        # Some models send the arguments as a JSON string instead of an object.
        try:
            raw_input = json.loads(raw_input)
        except json.JSONDecodeError:
            return json.dumps({"INVALID_INPUT": raw_input, "problems": "arguments are not valid JSON"}), True
    try:
        args = model.model_validate(raw_input)
    except ValidationError as exc:
        # Tell the model exactly what was wrong, so it can fix the call and retry.
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
        return json.dumps({"INVALID_INPUT": json.dumps(raw_input, default=str), "problems": problems}), True
    try:
        return json.dumps(handler(args)), False
    except BookingError as exc:
        return json.dumps({"error": str(exc)}), True
