"""Terminal entry point for the AI Conversation Companion.

    UI (this file)
     -> Conversation Manager  (conversation/manager.py)
     -> Agent                 (agent/companion.py)
         -> LLM     (llm/provider.py)
         -> Memory  (memory/memory_manager.py)
         -> Tools   (agent/tools.py)
     -> SQLite (memory/database.py)
"""

from __future__ import annotations

import sys

from agent.companion import Companion
from config.settings import ConfigurationError, load_settings
from conversation.manager import Conversation, ConversationManager
from llm.base import LLMError
from llm.provider import get_llm
from memory.database import get_connection, init_db
from memory.memory_manager import MemoryManager

HELP_TEXT = """\
Commands:
  /new [title]     Start a new conversation (optionally titled)
  /conversations   List saved conversations and switch to one by id
  /switch <id>     Continue a specific conversation
  /memory          List everything in long-term memory
  /clear           Clear the current conversation's message history
  /help            Show this help
  /quit            Exit
"""


def _print_banner(conversation: Conversation) -> None:
    print("AI Conversation Companion")
    print("=" * len("AI Conversation Companion"))
    print(f"Conversation: {conversation.title} (id {conversation.id})")
    print("Type /help to see available commands.\n")


def _get_or_create_current_conversation(conversations: ConversationManager) -> Conversation:
    existing = conversations.list_conversations()
    if existing:
        return existing[0]  # most recently updated
    return conversations.create_conversation("General")


def _handle_command(
    command: str,
    args: str,
    conversations: ConversationManager,
    memories: MemoryManager,
    current: Conversation,
) -> tuple[Conversation, bool]:
    """Returns (possibly new current conversation, should_quit)."""

    if command in ("/quit", "/exit"):
        print("Companion: Talk soon.")
        return current, True

    if command == "/help":
        print(HELP_TEXT)
        return current, False

    if command == "/new":
        title = args.strip() or "New conversation"
        new_conversation = conversations.create_conversation(title)
        print(f"Started conversation '{new_conversation.title}' (id {new_conversation.id}).")
        return new_conversation, False

    if command == "/conversations":
        all_conversations = conversations.list_conversations()
        if not all_conversations:
            print("No conversations yet.")
        for conv in all_conversations:
            marker = "*" if conv.id == current.id else " "
            print(f" {marker} [{conv.id}] {conv.title}  (updated {conv.updated_at})")
        print("Use /switch <id> to continue one.")
        return current, False

    if command == "/switch":
        try:
            target_id = int(args.strip())
        except ValueError:
            print("Usage: /switch <conversation id>")
            return current, False
        target = conversations.get_conversation(target_id)
        if target is None:
            print(f"No conversation with id {target_id}. Use /conversations to list them.")
            return current, False
        print(f"Switched to conversation '{target.title}' (id {target.id}).")
        return target, False

    if command == "/memory":
        all_memories = memories.list_memories()
        if not all_memories:
            print("No long-term memories yet.")
        for memory in all_memories:
            print(f" [{memory.id}] ({memory.category}) {memory.content}")
        return current, False

    if command == "/clear":
        conversations.clear_conversation(current.id)
        print(f"Cleared messages in '{current.title}'.")
        return current, False

    print(f"Unknown command '{command}'. Type /help for a list of commands.")
    return current, False


def run() -> int:
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        print("Copy .env.example to .env and fill it in, then try again.", file=sys.stderr)
        return 1

    try:
        conn = get_connection(settings.database_path)
        init_db(conn)
    except RuntimeError as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        return 1

    try:
        llm = get_llm(settings)
    except LLMError as exc:
        print(f"LLM configuration error: {exc}", file=sys.stderr)
        return 1

    conversations = ConversationManager(conn)
    memories = MemoryManager(conn)
    companion = Companion(llm, conversations, memories)

    current = _get_or_create_current_conversation(conversations)
    _print_banner(current)

    while True:
        try:
            raw = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nCompanion: Talk soon.")
            break

        text = raw.strip()
        if not text:
            continue

        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            command = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""
            current, should_quit = _handle_command(command, args, conversations, memories, current)
            if should_quit:
                break
            continue

        try:
            reply = companion.respond(current.id, text)
        except LLMError as exc:
            print(f"Companion: I couldn't reach the language model ({exc}).")
            continue
        except ValueError as exc:
            print(f"Companion: {exc}")
            continue

        print(f"Companion: {reply}")

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
