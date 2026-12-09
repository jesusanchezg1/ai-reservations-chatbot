"""Business data (menu, hours, policies) and the reservation store.

Everything the assistant is allowed to say about the restaurant comes from
data/business.json, and every reservation goes through the rules here, so the
model can never invent a table that does not exist.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class BookingError(ValueError):
    """A request the business rules reject. The message is shown to the model."""


@dataclass(frozen=True)
class Business:
    data: dict

    @classmethod
    def load(cls, path: Path) -> "Business":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.data["timezone"])

    @property
    def rules(self) -> dict:
        return self.data["reservations"]

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def opening_hours(self, day: date) -> tuple[time, time] | None:
        hours = self.data["hours"][WEEKDAYS[day.weekday()]]
        if not hours:
            return None
        return time.fromisoformat(hours[0]), time.fromisoformat(hours[1])

    def seating_times(self, day: date) -> list[time]:
        """Every bookable start time on a day, ignoring how full it is."""
        hours = self.opening_hours(day)
        if hours is None:
            return []
        opens, closes = hours
        step = timedelta(minutes=self.rules["slot_minutes"])
        last = datetime.combine(day, closes) - timedelta(minutes=self.rules["last_seating_minutes_before_close"])
        slot = datetime.combine(day, opens)
        out = []
        while slot <= last:
            out.append(slot.time())
            slot += step
        return out

    def knowledge_base(self) -> str:
        """The restaurant facts as plain text for the system prompt (stable, so it caches)."""
        d = self.data
        lines = [
            f"Name: {d['name']}",
            f"Tagline: {d['tagline']}",
            f"Address: {d['address']}",
            f"Phone: {d['phone']}",
            f"Email: {d['email']}",
            f"Time zone: {d['timezone']}",
            "",
            "Opening hours:",
        ]
        for day in WEEKDAYS:
            hours = d["hours"][day]
            lines.append(f"- {day.capitalize()}: " + (f"{hours[0]}–{hours[1]}" if hours else "closed"))
        r = d["reservations"]
        lines += [
            "",
            f"Reservations: {r['min_party']}–{r['max_party']} guests, every {r['slot_minutes']} minutes, "
            f"last seating {r['last_seating_minutes_before_close']} minutes before closing, "
            f"up to {r['booking_window_days']} days ahead.",
            "",
            "Policies:",
            *[f"- {p}" for p in d["policies"]],
            "",
            f"Catering and private events: {d['catering']}",
            "",
            "Menu (prices in USD):",
        ]
        for item in d["menu"]:
            extra = []
            if item["tags"]:
                extra.append("tags: " + ", ".join(item["tags"]))
            extra.append("allergens: " + (", ".join(item["allergens"]) if item["allergens"] else "none listed"))
            lines.append(f"- [{item['section']}] {item['name']} — ${item['price']}. {item['description']} ({'; '.join(extra)})")
        return "\n".join(lines)


class Store:
    """SQLite storage for reservations and catering requests."""

    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS reservations (
                code TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                day TEXT NOT NULL,
                slot TEXT NOT NULL,
                party_size INTEGER NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS catering_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                contact TEXT NOT NULL,
                event_date TEXT NOT NULL,
                guests INTEGER NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def booked_covers(self, day: date, slot: time) -> int:
        row = self._db.execute(
            "SELECT COALESCE(SUM(party_size), 0) FROM reservations WHERE day = ? AND slot = ?",
            (day.isoformat(), slot.strftime("%H:%M")),
        ).fetchone()
        return int(row[0])

    def list_reservations(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM reservations ORDER BY day, slot").fetchall()
        return [dict(r) for r in rows]

    def list_catering(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM catering_requests ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


class Reservations:
    """Availability and booking rules on top of the store."""

    def __init__(self, business: Business, store: Store):
        self.business = business
        self.store = store

    def _check_day(self, day: date) -> None:
        today = self.business.now().date()
        if day < today:
            raise BookingError(f"{day.isoformat()} is in the past. Today is {today.isoformat()}.")
        window = self.business.rules["booking_window_days"]
        if day > today + timedelta(days=window):
            raise BookingError(f"Reservations open only {window} days ahead.")
        if self.business.opening_hours(day) is None:
            raise BookingError(f"The restaurant is closed on {WEEKDAYS[day.weekday()].capitalize()}s.")

    def _check_party(self, party_size: int) -> None:
        r = self.business.rules
        if party_size < r["min_party"]:
            raise BookingError("The party size must be at least 1.")
        if party_size > r["max_party"]:
            raise BookingError(
                f"Online reservations are for up to {r['max_party']} guests. "
                "Larger groups go to the events team: offer to take a catering/events request."
            )

    def available_slots(self, day: date, party_size: int) -> list[str]:
        self._check_day(day)
        self._check_party(party_size)
        now = self.business.now()
        cap = self.business.rules["covers_per_slot"]
        slots = []
        for slot in self.business.seating_times(day):
            start = datetime.combine(day, slot, tzinfo=self.business.tz)
            if start <= now + timedelta(minutes=30):
                continue  # too late to book this slot today
            if self.store.booked_covers(day, slot) + party_size <= cap:
                slots.append(slot.strftime("%H:%M"))
        return slots

    def book(self, name: str, phone: str, day: date, slot: time, party_size: int, notes: str = "") -> dict:
        slot_text = slot.strftime("%H:%M")
        with self.store._lock:
            if slot_text not in self.available_slots(day, party_size):
                raise BookingError(f"{slot_text} on {day.isoformat()} is not available for {party_size}. Check availability again.")
            code = "CA-" + secrets.token_hex(3).upper()
            self.store._db.execute(
                "INSERT INTO reservations (code, name, phone, day, slot, party_size, notes, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (code, name, phone, day.isoformat(), slot_text, party_size, notes, self.business.now().isoformat()),
            )
            self.store._db.commit()
        return {"confirmation_code": code, "name": name, "date": day.isoformat(), "time": slot_text, "party_size": party_size}

    def save_catering(self, name: str, contact: str, event_date: date, guests: int, details: str) -> dict:
        if event_date < self.business.now().date():
            raise BookingError("The event date is in the past.")
        with self.store._lock:
            cur = self.store._db.execute(
                "INSERT INTO catering_requests (name, contact, event_date, guests, details, created_at) VALUES (?,?,?,?,?,?)",
                (name, contact, event_date.isoformat(), guests, details, self.business.now().isoformat()),
            )
            self.store._db.commit()
        return {"request_id": cur.lastrowid, "status": "received", "reply_within": "one business day"}
