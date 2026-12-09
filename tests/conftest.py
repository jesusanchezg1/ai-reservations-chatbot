"""Shared fixtures. The clock is frozen so the tests do not depend on today's date."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.business import Business, Reservations, Store
from app.config import ROOT

TZ = ZoneInfo("America/Chicago")
# Tuesday 8 December 2026, noon in Austin.
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=TZ)


def next_weekday(start: date, weekday: int) -> date:
    """The first date after `start` that falls on `weekday` (Monday = 0)."""
    days = (weekday - start.weekday()) % 7 or 7
    return start + timedelta(days=days)


@pytest.fixture
def frozen_clock(monkeypatch):
    def set_now(value: datetime = NOW):
        monkeypatch.setattr(Business, "now", lambda self: value)
        return value

    set_now()
    return set_now


@pytest.fixture
def business() -> Business:
    return Business.load(ROOT / "data" / "business.json")


@pytest.fixture
def reservations(business, tmp_path, frozen_clock) -> Reservations:
    return Reservations(business, Store(tmp_path / "test.sqlite3"))
