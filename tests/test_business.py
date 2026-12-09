"""Business rules: hours, slots, capacity and validation of tool inputs."""
from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta

import pytest

from app.assistant import guess_lang
from app.business import BookingError
from app.tools import TOOLS, run_tool

from .conftest import NOW, TZ, next_weekday

FRI = next_weekday(NOW.date(), 4)
MON = next_weekday(NOW.date(), 0)
SUN = next_weekday(NOW.date(), 6)


def test_clock_is_a_tuesday():
    assert NOW.weekday() == 1


def test_seating_times_follow_opening_hours(business):
    friday = business.seating_times(FRI)
    assert friday[0] == time(17, 0) and friday[-1] == time(21, 30)  # closes 23:00, last seating 90 min before
    assert len(friday) == 10
    sunday = business.seating_times(SUN)
    assert sunday[0] == time(11, 0) and sunday[-1] == time(19, 30)
    assert business.seating_times(MON) == []


def test_closed_past_and_too_far_dates_are_rejected(reservations):
    with pytest.raises(BookingError, match="closed"):
        reservations.available_slots(MON, 2)
    with pytest.raises(BookingError, match="past"):
        reservations.available_slots(NOW.date() - timedelta(days=1), 2)
    with pytest.raises(BookingError, match="60 days"):
        reservations.available_slots(NOW.date() + timedelta(days=61), 2)


def test_large_parties_go_to_the_events_team(reservations):
    with pytest.raises(BookingError, match="events team"):
        reservations.available_slots(FRI, 11)


def test_same_day_slots_need_30_minutes_notice(reservations, frozen_clock):
    frozen_clock(datetime(2026, 12, 8, 17, 40, tzinfo=TZ))  # Tuesday 5:40 pm
    slots = reservations.available_slots(NOW.date(), 2)
    assert slots[0] == "18:30"
    assert "18:00" not in slots


def test_capacity_per_slot(reservations):
    for _ in range(4):
        reservations.book("Ana", "512-555-0100", FRI, time(19, 0), 10)  # 40 covers = full
    assert "19:00" not in reservations.available_slots(FRI, 1)
    assert "19:30" in reservations.available_slots(FRI, 1)
    with pytest.raises(BookingError, match="not available"):
        reservations.book("Luis", "512-555-0101", FRI, time(19, 0), 1)


def test_booking_returns_a_code_and_is_stored(reservations):
    result = reservations.book("Ana López", "(512) 555-0100", FRI, time(19, 30), 4, "birthday")
    assert re.fullmatch(r"CA-[0-9A-F]{6}", result["confirmation_code"])
    rows = reservations.store.list_reservations()
    assert rows[0]["name"] == "Ana López" and rows[0]["party_size"] == 4 and rows[0]["slot"] == "19:30"


def test_run_tool_check_availability(reservations):
    output, is_error = run_tool(reservations, "check_availability", {"date": FRI.isoformat(), "party_size": 2})
    assert not is_error
    assert json.loads(output)["available_times"][0] == "17:00"


@pytest.mark.parametrize(
    "tool, raw",
    [
        ("check_availability", {"date": "next friday", "party_size": 2}),
        ("check_availability", {"date": "2026-12-11", "party_size": 2, "extra": "x"}),
        ("create_reservation", {"name": "Ana", "phone": "call me", "date": "2026-12-11", "time": "19:00", "party_size": 2}),
        ("create_reservation", {"name": "Ana", "phone": "512-555-0100", "date": "2026-12-11", "party_size": 2}),
    ],
)
def test_run_tool_rejects_bad_input_without_running(reservations, tool, raw):
    output, is_error = run_tool(reservations, tool, raw)
    assert is_error
    assert "INVALID_INPUT" in json.loads(output)
    assert reservations.store.list_reservations() == []


def test_run_tool_reports_business_errors(reservations):
    output, is_error = run_tool(reservations, "check_availability", {"date": MON.isoformat(), "party_size": 2})
    assert is_error and "closed" in json.loads(output)["error"]
    output, is_error = run_tool(reservations, "delete_everything", {})
    assert is_error and "Unknown tool" in json.loads(output)["error"]


def test_catering_request_is_saved(reservations):
    output, is_error = run_tool(reservations, "save_catering_request", {
        "name": "Marta", "contact": "marta@example.com", "event_date": "2027-01-15", "guests": 30,
        "details": "Office party, taco bar",
    })
    assert not is_error and json.loads(output)["status"] == "received"
    assert reservations.store.list_catering()[0]["guests"] == 30


def test_every_tool_is_a_function_with_a_schema():
    for tool in TOOLS:
        assert tool["type"] == "function"
        assert tool["function"]["parameters"]["type"] == "object"


def test_knowledge_base_has_hours_and_allergens(business):
    kb = business.knowledge_base()
    assert "Monday: closed" in kb
    assert "Mole poblano" in kb and "peanuts" in kb


def test_guess_lang():
    assert guess_lang("Hola, quiero una mesa para 4") == "es"
    assert guess_lang("Do you have vegan tacos?") == "en"

