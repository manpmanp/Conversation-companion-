# AI Conversation Companion (v0.1)

A working prototype of a personal AI conversation companion: a terminal chat
partner with persistent conversation history, long-term memory, a
consistent personality, and a pluggable tool-calling architecture. Built to
be small and runnable, not production-scale.

## Requirements

- Python 3.11+ (developed and tested on 3.11; should also work on 3.12+)
- Dependencies in `requirements.txt` (`python-dotenv`, `anthropic`, `pytest`)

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
  and memory persistence - completely offline.

`.env` is git-ignored; never commit real API keys.

## Running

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
AI Conversation Companion
=========================
Conversation: General (id 1)
Type /help to see available commands.

You: How should you answer me?
Companion: I prefer concise answers.
```

## Testing

```bash
pytest
```

Tests never call a real AI provider - the LLM layer is mocked or replaced
with test doubles, so the suite runs offline and deterministically.

## Commands

| Command             | Effect                                             |
|----------------------|-----------------------------------------------------|
| `/new [title]`        | Start a new conversation, optionally titled          |
| `/conversations`      | List saved conversations                             |
| `/switch <id>`        | Continue a specific saved conversation                |
| `/memory`              | List everything stored in long-term memory            |
| `/clear`               | Clear the current conversation's message history      |
| `/help`                | Show the command list                                  |
| `/quit`                | Exit                                                    |

The app resumes your most recently updated conversation automatically on
startup, so `/switch` is only needed to jump between multiple conversations.

## Architecture

```
UI (main.py)
 -> Conversation Manager (conversation/manager.py)
 -> Agent (agent/companion.py)
     -> LLM     (llm/provider.py, behind llm/base.py)
     -> Memory  (memory/memory_manager.py)
     -> Tools   (agent/tools.py)
 -> SQLite (memory/database.py, data/companion.db)
```

- **LLM layer** (`llm/`): `LLM` is an abstract interface
  (`generate(messages, tools, system_prompt) -> LLMResponse`). Provider-specific
  code (the Anthropic SDK, message/tool format conversion) lives entirely in
  `llm/provider.py`; nothing else in the app imports the `anthropic` package.
  The provider and model are chosen purely from `LLM_PROVIDER`/`LLM_MODEL`.
- **Agent** (`agent/companion.py`): the single agent in v0.1. For each user
  message it: persists the message, checks for an explicit "remember ..."
  request, retrieves a handful of relevant long-term memories, builds the
  system prompt (`agent/personality.py`), calls the LLM, executes any tool
  calls it asks for (`agent/tools.py`) and loops the results back until it
  gets a final answer, then persists and returns the reply.
- **Conversation manager** (`conversation/manager.py`): CRUD over
  conversations and their messages - the short-term, ordered chat history.
- **Memory manager** (`memory/memory_manager.py`): a separate long-term
  store of standalone facts (`save_memory`, `search_memories`, `get_memory`,
  `list_memories`, `update_memory`, `delete_memory`). Retrieval is plain
  keyword overlap over SQLite text columns - no embeddings or vector store -
  but the API is shaped so a future version can swap the ranking internals
  for a vector search without changing any caller.
- **Storage** (`memory/database.py`): a single SQLite file
  (`data/companion.db`) with three tables - `conversations`, `messages`,
  `memories` - accessed only through parameterized queries.

## Security notes

- No shell/OS command execution is exposed to the model. The `calculator`
  tool evaluates expressions through a character whitelist (digits and
  `+ - * / ( ) .` only) before calling `eval`, so no names, attributes, or
  statements can reach it.
- API keys are read from the environment/`.env` only, never hard-coded or
  logged, and `.env` is git-ignored.

## What's next (v0.2 ideas)

- Replace keyword memory search with embeddings/vector similarity while
  keeping the same `MemoryManager` API.
- Automatic memory extraction (summarize a finished conversation into
  long-term memories) instead of relying only on explicit "remember" requests.
- More tools: web search, local file access, calendar.
- A second real LLM provider (e.g. OpenAI) to prove out the abstraction with
  more than one backend.
- Streaming responses in the terminal UI instead of waiting for the full reply.
- Voice input/output (speech-to-text / text-to-speech) as a new UI layer on
  top of the same agent.
