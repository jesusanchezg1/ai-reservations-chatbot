"""Settings from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://localhost:11434"
    model: str = "llama3.1:8b"  # Llama 3.1 supports tool calling in Ollama
    temperature: float = 0.2  # low: steadier answers and tool calls
    max_reply_tokens: int = 800
    context_tokens: int = 8192  # room for the restaurant facts plus the conversation
    timeout_seconds: float = 180.0  # a local model can be slow on the first message
    business_file: Path = ROOT / "data" / "business.json"
    database_file: Path = ROOT / "data" / "bookings.sqlite3"
    admin_token: str = ""
    max_message_chars: int = 800
    max_turns_per_session: int = 40
    rate_limit_per_minute: int = 12

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        d = cls()
        return cls(
            ollama_url=env.get("OLLAMA_URL", d.ollama_url),
            model=env.get("OLLAMA_MODEL", d.model),
            temperature=float(env.get("LLM_TEMPERATURE", d.temperature)),
            max_reply_tokens=int(env.get("MAX_REPLY_TOKENS", d.max_reply_tokens)),
            context_tokens=int(env.get("CONTEXT_TOKENS", d.context_tokens)),
            timeout_seconds=float(env.get("LLM_TIMEOUT_SECONDS", d.timeout_seconds)),
            business_file=Path(env.get("BUSINESS_FILE", d.business_file)),
            database_file=Path(env.get("DATABASE_FILE", d.database_file)),
            admin_token=env.get("ADMIN_TOKEN", d.admin_token),
            max_message_chars=int(env.get("MAX_MESSAGE_CHARS", d.max_message_chars)),
            max_turns_per_session=int(env.get("MAX_TURNS_PER_SESSION", d.max_turns_per_session)),
            rate_limit_per_minute=int(env.get("RATE_LIMIT_PER_MINUTE", d.rate_limit_per_minute)),
        )
