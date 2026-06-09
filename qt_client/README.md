# LangGraph Qt Client

A PyQt5 desktop application that connects to a running **LangGraph** server, providing:

- 🔐 **User authentication** — register & login via local SQLite
- 🤖 **Agent list** — browse all assistants registered on the LangGraph server
- 💬 **Conversation history** — per-user, per-agent thread list (stored in SQLite)
- 📜 **Chat history** — each conversation's full message history, loaded from the server
- ⚡ **Streaming chat** — real-time token streaming via SSE
- ⚙️ **LLM Config editor** — edit `src/config/LLMConfig.json` from the GUI with optional server restart

---

## Folder structure

```
qt_client/
├── main.py                  ← entry point
├── requirements.txt
├── README.md
├── database/
│   ├── __init__.py
│   └── db.py                ← SQLite: users + user_threads tables
├── api/
│   ├── __init__.py
│   └── langgraph_client.py  ← HTTP client for LangGraph REST API
└── ui/
    ├── __init__.py
    ├── login_window.py      ← Login / Register dialog
    ├── main_window.py       ← Main window (agent list + conversations + chat)
    └── config_window.py     ← LLM Config editor (reads/writes LLMConfig.json)
```

---

## Quick start

### 1. Install dependencies

```bash
cd qt_client
pip install -r requirements.txt
```

### 2. Start the LangGraph server (in another terminal)

```bash
# From the project root
langgraph dev
# Server starts at http://localhost:2024
```

### 3. Run the Qt client

```bash
cd qt_client
python main.py
```

Custom server URL:

```bash
python main.py --url http://localhost:2024
```

---

## Features in detail

### Login / Register

- Passwords are hashed with SHA-256 before storage.
- The SQLite database file is created automatically at `qt_client/database/app.db`.

### Agent List

- Fetched from `POST /assistants/search` on the LangGraph server.
- Click the **↻** button to refresh.

### Conversations

- Each conversation maps to a **LangGraph thread** (`thread_id`).
- The thread stores full message history on the server side — the Qt client stores only the mapping (`user_id ↔ thread_id`) in SQLite.
- Click **＋** to create a new thread, **✕** to remove the local record.

### Chat

- Messages are streamed token-by-token using `POST /threads/{id}/runs/stream`.
- The agent graph receives each message as `{"changeme": "<user text>", "messages": [...]}`.
- LangGraph automatically maintains context across runs within the same thread.
- Press **Ctrl+Enter** or click **Send** to submit.
- Click **Stop** to cancel the current run.

### LLM Config Editor

Accessible from **⚙ Settings → LLM Config…**

| Field | Description |
|-------|-------------|
| Active | Which provider to use (`openai`, `claude`, `google`, …) |
| Model | Model name, e.g. `gpt-4o` |
| API Key | API key or `${ENV_VAR}` placeholder |
| Base URL | Optional proxy / custom base URL |
| Temperature | 0.0 – 2.0 |
| Max Tokens | 1 – 128 000 |

- **Save** — writes `src/config/LLMConfig.json` and reminds you to restart the server.
- **💾 Save & Restart Server** — saves the file and attempts to restart `langgraph dev`
  in the background (best-effort; may not work in all environments).

---

## SQLite schema

```sql
-- users
CREATE TABLE users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,  -- SHA-256 hex
    created_at    TEXT    NOT NULL
);

-- per-user thread records
CREATE TABLE user_threads (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    thread_id  TEXT    NOT NULL,   -- LangGraph thread_id
    agent_id   TEXT    NOT NULL,   -- assistant_id
    title      TEXT    NOT NULL DEFAULT 'New Conversation',
    created_at TEXT    NOT NULL,
    updated_at TEXT    NOT NULL
);
```

---

## Requirements

| Package | Version |
|---------|---------|
| PyQt5   | ≥ 5.15  |
| requests | ≥ 2.31 |

Python 3.10+ recommended (uses `X | Y` union type hints).
