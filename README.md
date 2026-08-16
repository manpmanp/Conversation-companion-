# AI Conversation Companion

A working prototype of a personal AI conversation companion: persistent
conversation history, long-term memory, a consistent personality, and a
pluggable tool-calling architecture, with two interchangeable UIs on the
same agent - a terminal chat and a voice-only mobile web app. Built to be
small and runnable, not production-scale.

## Requirements

- Python 3.11+ (developed and tested on 3.11; should also work on 3.12+)
- Dependencies in `requirements.txt` (`python-dotenv`, `anthropic`, `flask`, `pytest`)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows (cmd/PowerShell)
pip install -r requirements.txt
```

## Configuration

Copy the example env file and edit it:

```bash
cp .env.example .env
```

```
LLM_PROVIDER=anthropic       # "anthropic" or "mock"
LLM_MODEL=claude-sonnet-5    # only used by real providers
LLM_API_KEY=                 # required for LLM_PROVIDER=anthropic
DATABASE_PATH=./data/companion.db
```

- `LLM_PROVIDER=anthropic` talks to the real Anthropic API and requires
  `LLM_API_KEY`.
- `LLM_PROVIDER=mock` needs no API key or network access at all. It runs a
  small set of deterministic heuristics (greetings, memory recall, and the
  two built-in tools) so you can try the whole app - including tool calling
  and memory persistence - completely offline. It does **not** drive the
  persona tools (see below), since that needs a real model deciding when to
  call them.

`.env` is git-ignored; never commit real API keys.

## Two ways to run it

### 1. Terminal chat (`main.py`)

```bash
python main.py
```

```
AI Conversation Companion
=========================
Conversation: General (id 1)
Type /help to see available commands.

You: Hello
Companion: Hello. What would you like to talk about?
You: Remember that I prefer concise answers.
Companion: I prefer concise answers.
You: /quit
Companion: Talk soon.
```

Restart it and the same conversation and memory are still there:

```
$ python main.py
You: How should you answer me?
Companion: I prefer concise answers.
```

Commands: `/new [title]`, `/conversations`, `/switch <id>`, `/memory`,
`/clear`, `/help`, `/quit`. The app resumes your most recently updated
conversation automatically on startup.

### 2. Voice / mobile web app (`server.py`)

```bash
python server.py
```

This starts a small web server (default port 8000) serving a voice-only,
mobile-first page: no text box at all - tap the mic, talk, the companion
replies out loud. It reuses the exact same agent, memory, and tool-calling
code as the terminal app.

```
AI Companion voice server running on http://0.0.0.0:8000
Open that address (use your machine's LAN IP instead of 0.0.0.0) on your phone's browser.
```

**To open it on your phone:** this process needs to be reachable from the
phone - either run it on a machine on the same Wi-Fi network and open
`http://<that machine's LAN IP>:8000` in the phone's browser, or deploy
`server.py` somewhere with a public address (Render, Fly.io, a VPS, etc.)
and open that instead. There's no bundled tunnel/public URL - be clear-eyed
that "runnable on mobile" here means "a mobile-friendly web app you host,"
not an app-store app.

**Voice support:** the page uses the browser's built-in Web Speech API
(`SpeechRecognition` for listening, `speechSynthesis` for talking back) -
no extra API keys, nothing to install. This works well in Chrome on
Android and desktop; on iOS Safari, speech *output* is reliable but speech
*input* support varies by iOS version and can be flaky. If the browser
doesn't support speech input at all, the page says so and disables the mic
rather than falling back to typing.

## Personas

The companion can be more than one character. A **persona** is a name plus
a personality description; exactly one is active at a time, and it plugs
into the same non-negotiable honesty rules (`agent/personality.py`) that
apply no matter which persona is active - a persona changes voice, not the
rules against fabricating memories or actions.

- A `Default` persona is seeded automatically.
- The web app shows all personas as tappable chips and lets you switch
  between them directly.
- The companion can also switch or create personas itself, mid-conversation,
  via tool calls (`list_personas` / `switch_persona` / `create_persona` in
  `agent/tools.py`) - e.g. saying "can you be a sarcastic pirate named Jack"
  to a real LLM provider will actually create and switch to that persona,
  not just play-act it in text. (The offline `mock` provider doesn't drive
  these tools - try it with `LLM_PROVIDER=anthropic` to see this in action.)

## Testing

```bash
pytest
```

68 tests, all offline - the LLM layer is mocked or replaced with test
doubles, so the suite never calls a real AI provider.

## Architecture

```
Terminal UI (main.py)          Voice/mobile UI (server.py + web/index.html)
        \                                  /
         -> Conversation Manager (conversation/manager.py)
         -> Agent (agent/companion.py)
             -> LLM      (llm/provider.py, behind llm/base.py)
             -> Memory   (memory/memory_manager.py)
             -> Personas (memory/persona_manager.py)
             -> Tools    (agent/tools.py, incl. persona tools)
         -> SQLite (memory/database.py, data/companion.db)
```

- **LLM layer** (`llm/`): `LLM` is an abstract interface
  (`generate(messages, tools, system_prompt) -> LLMResponse`). Provider-specific
  code (the Anthropic SDK, message/tool format conversion) lives entirely in
  `llm/provider.py`; nothing else in the app imports the `anthropic` package.
  The provider and model are chosen purely from `LLM_PROVIDER`/`LLM_MODEL`.
- **Agent** (`agent/companion.py`): the single agent. For each user message
  it: persists the message, checks for an explicit "remember ..." request,
  retrieves a handful of relevant long-term memories, builds the system
  prompt from the active persona + core rules (`agent/personality.py`),
  calls the LLM, executes any tool calls it asks for (`agent/tools.py`,
  including persona switches) and loops the results back until it gets a
  final answer, then persists and returns the reply.
- **Conversation manager** (`conversation/manager.py`): CRUD over
  conversations and their messages - the short-term, ordered chat history.
- **Memory manager** (`memory/memory_manager.py`): a separate long-term
  store of standalone facts (`save_memory`, `search_memories`, `get_memory`,
  `list_memories`, `update_memory`, `delete_memory`), idempotent on exact
  duplicate content. Retrieval is plain keyword overlap over SQLite text
  columns - no embeddings or vector store - but the API is shaped so a
  future version can swap the ranking internals for a vector search
  without changing any caller.
- **Persona manager** (`memory/persona_manager.py`): CRUD over personas,
  with exactly one active at a time; seeds a `Default` persona automatically.
- **Storage** (`memory/database.py`): a single SQLite file
  (`data/companion.db`) with four tables - `conversations`, `messages`,
  `memories`, `personas` - accessed only through parameterized queries.
- **`server.py`**: a thin Flask layer (JSON API + static file serving)
  around the exact same `Companion`/`ConversationManager`/`MemoryManager`/
  `PersonaManager` objects `main.py` uses - a second UI, not a second app.

## Security notes

- No shell/OS command execution is exposed to the model. The `calculator`
  tool evaluates expressions through a character whitelist (digits and
  `+ - * / ( ) .` only) before calling `eval`, so no names, attributes, or
  statements can reach it.
- API keys are read from the environment/`.env` only, never hard-coded or
  logged, and `.env` is git-ignored.
- `server.py`'s dev server (`app.run(...)`) is fine for LAN/personal use as
  shipped; put a real WSGI server behind it before exposing it publicly.

## What's next (v0.2 ideas)

- Replace keyword memory search with embeddings/vector similarity while
  keeping the same `MemoryManager` API.
- Automatic memory extraction (summarize a finished conversation into
  long-term memories) instead of relying only on explicit "remember" requests.
- More tools: web search, local file access, calendar.
- A second real LLM provider (e.g. OpenAI) to prove out the abstraction with
  more than one backend.
- A proper deploy target (Render/Fly.io + HTTPS) so the voice web app has a
  real public phone-reachable address instead of "same Wi-Fi network."
- A PWA manifest/service worker so the voice app can be "added to home
  screen" like a native app.
- Continuous (non tap-to-talk) listening once feedback/echo between TTS
  output and mic input is handled properly.
