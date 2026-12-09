# AI Reservations Chatbot

An AI chat assistant for a restaurant website. It answers questions about the menu, allergens, hours and policies, checks real availability, books tables and takes catering requests, in English or Spanish. It runs Llama 3.1 locally with Ollama (no per-message API fees), with FastAPI and a dependency-free JavaScript widget.

> **Portfolio demo.** Casa Ámbar is a fictitious restaurant. Its address, phone number and menu are not real.

![Chat widget on the demo restaurant website](screenshots/demo-ui.png)

![How it works](screenshots/how-it-works.png)

## What it does

- **Answers from the business's own data only.** Menu, prices, allergens, hours and policies come from `data/business.json`. When something is not there, the assistant says so and gives the phone number.
- **Books tables against real rules.** Opening hours, 30-minute slots, last seating, seats per slot and the booking window are enforced in Python, not by the model. The assistant can only offer times that the `check_availability` tool returned.
- **Confirms before it writes.** It summarizes name, phone, date, time and party size and books only after a clear "yes". Every booking gets a confirmation code.
- **Hands large groups to people.** Parties of 11 or more and private events become a catering request for the events team.
- **Streams replies** word by word, and shows what it is doing ("Checking availability…").
- **Bilingual:** replies in the guest's language (English or Spanish).
- **Admin page** at `/admin?token=…` lists reservations and catering requests.

## How it works

```mermaid
sequenceDiagram
    participant B as Browser widget
    participant S as FastAPI server
    participant L as Llama 3.1 (Ollama)
    participant D as SQLite
    B->>S: POST /api/chat (message)
    S->>L: POST /api/chat, streaming (system prompt + tools + history)
    L-->>S: text chunks / tool_calls
    S-->>B: Server-Sent Events (text, status)
    S->>S: validate tool arguments (pydantic)
    S->>D: check availability / book
    S->>L: tool result
    L-->>S: final answer
    S-->>B: text, done
```

1. The widget posts the guest's message to `/api/chat` and reads the reply as Server-Sent Events.
2. The server streams the model's reply from Ollama. If the model calls a tool, the server validates the arguments with pydantic, runs the tool against the reservation rules and SQLite, sends the result back, and continues until the model answers.
3. The conversation history is kept on the server per chat session (in memory, with idle expiry).

### Safeguards

| Risk | What the code does |
|---|---|
| The model invents a free table | Availability and booking live in `app/business.py`. A booking re-checks availability inside a lock. |
| Malformed or truncated tool arguments | Every tool call is validated with strict pydantic models (`extra="forbid"`, formats, ranges). Invalid arguments go back to the model as an error and are never run. A reply cut off by the length limit never runs its tool calls. |
| Booking without consent | The system prompt requires a summary and an explicit confirmation before `create_reservation`. |
| Off-topic use or prompt injection | The assistant only helps with the restaurant and declines requests to ignore its instructions. Tools can only do what the Python code allows, whatever the model writes. |
| Abuse on a public page | Per-IP rate limit, message length limit, maximum turns per chat, one reply at a time per chat. |
| Allergies | The assistant lists the allergens on the menu and always says that the kitchen cannot guarantee an allergen-free dish. |
| Errors | If Ollama is not running, the model is not downloaded, or a reply times out or comes back empty, the reply ends with a friendly message and the turn is rolled back, so the chat keeps working. |

### Model and Ollama details

- Model: `llama3.1:8b` by default (Llama 3.1 supports tool calling in Ollama). Any Ollama model with tool support works; set `OLLAMA_MODEL`.
- Streaming with Ollama's native `POST /api/chat` (one JSON object per line), forwarded to the browser as Server-Sent Events.
- Tool calling with a manual loop, capped at 6 rounds per message.
- Low temperature (0.2) for steadier answers and tool calls; 8,192-token context so the restaurant facts and the conversation fit.
- The long system prompt comes first and today's date last, so Ollama can reuse the same prompt prefix between turns.
- An 8B model is fast enough for a demo on a laptop, but it makes more mistakes than large hosted models. That is why the rules live in code: the model can only offer times the tool returned, and every tool call is validated.

## Tech stack

Python 3.11+, FastAPI, Uvicorn, httpx, pydantic v2, SQLite, Ollama with Llama 3.1, vanilla JavaScript and CSS, pytest. Docker image included.

## Run it locally

Install Ollama from https://ollama.com/download, start it, and download the model (about 4.9 GB, once):

```bash
ollama pull llama3.1:8b
```

Then, in the project folder:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt
```

```bash
uvicorn app.main:create_app --factory --reload
```

Open http://localhost:8000 and click the chat bubble.

No API key is needed: the model runs on your machine. 8 GB of RAM is the minimum for `llama3.1:8b`; 16 GB is more comfortable. The first message is slower while the model loads.

Settings are environment variables; see `.env.example`. To load a `.env` file into your shell:

```bash
set -a; source .env; set +a
```

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_MODEL` | `llama3.1:8b` | Any Ollama model with tool support |
| `LLM_TEMPERATURE` | `0.2` | Lower is steadier |
| `MAX_REPLY_TOKENS` | `800` | Output limit per reply |
| `CONTEXT_TOKENS` | `8192` | Context window passed to Ollama |
| `LLM_TIMEOUT_SECONDS` | `180` | How long to wait for a reply |
| `ADMIN_TOKEN` | empty | Token for `/admin`; empty disables the page |
| `MAX_MESSAGE_CHARS` | `800` | Longest guest message |
| `MAX_TURNS_PER_SESSION` | `40` | Messages per chat |
| `RATE_LIMIT_PER_MINUTE` | `12` | Messages per minute per IP |
| `BUSINESS_FILE` | `data/business.json` | Business data |
| `DATABASE_FILE` | `data/bookings.sqlite3` | SQLite file |

## Tests

```bash
pytest
```

33 tests run offline in about a second, without Ollama or a model. The chat tests replace Ollama with a scripted fake that streams the same line-by-line JSON, so the whole loop is tested: tool calls, invalid and cut-off tool calls, arguments sent as a string, Ollama errors (model not found, error mid-stream, server down), empty replies, endless tool loops, request parameters, rate limits and input limits.

## Docker

```bash
docker build -t ai-reservations-chatbot .
```

```bash
docker run --rm -p 8000:8000 --env-file .env -v chatbot-data:/app/var ai-reservations-chatbot
```

The container reaches Ollama on your computer at `http://host.docker.internal:11434` (the image's default `OLLAMA_URL`; on Linux add `--add-host=host.docker.internal:host-gateway`). Reservations are stored in the `chatbot-data` volume.

## Deploying

The app and the model can run on one server. Ollama needs enough memory for the model (8 GB or more for `llama3.1:8b`); without a GPU, replies are slower. Before you put it on the internet:

- Do not expose Ollama's port (11434) to the internet; only the app should reach it.
- Run one instance: chat sessions are kept in memory. For several instances, move sessions to Redis and bookings to PostgreSQL.
- Keep SQLite on a persistent volume.
- Behind a reverse proxy, start Uvicorn with `--proxy-headers` and set `FORWARDED_ALLOW_IPS` to the proxy's address, so the rate limit sees each visitor's IP.
- Set a long random `ADMIN_TOKEN`, or leave it empty to turn `/admin` off.

## Adapting it to another business

- `data/business.json`: name, hours, reservation rules, policies, menu or services.
- `app/assistant.py`: the system prompt (`INSTRUCTIONS`).
- `app/tools.py`: tools and their validation. A dental clinic, a salon or a gym needs the same pattern with different rules.
- `static/`: widget text, colors and suggestion chips. The widget is self-contained and can be embedded in any site with one `<script>` and one stylesheet.

## Project structure

```
app/
  main.py        FastAPI app: pages, /api/chat (SSE), /admin, rate limits
  assistant.py   Ollama streaming + tool loop, system prompt, error handling
  tools.py       Tool schemas and pydantic validation
  business.py    Hours, slots, capacity, SQLite storage
  config.py      Settings from environment variables
data/business.json  The fictitious restaurant's data
static/          Demo website and chat widget (HTML, CSS, JS)
tests/           Business-rule tests and end-to-end chat tests with a fake Ollama
```

## Next steps for production

- SMS or email confirmations (Twilio, Amazon SES) and reminders.
- Sync with the restaurant's booking system or Google Calendar.
- WhatsApp channel through the WhatsApp Business Platform.
- Real admin login, cancellations and changes by confirmation code.
- An evaluation set of real guest questions to measure answer quality over time.

## Author

Jesús Sánchez González, full-stack developer (Go, Node.js, Python, Flutter, AWS). Built with AI-assisted development (Claude Code).

MIT License.
