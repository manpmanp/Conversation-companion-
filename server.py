"""Voice/mobile web server: serves the browser voice UI (web/index.html)
and a small JSON API in front of the same agent used by main.py.

    Browser (web/index.html: mic in via Web Speech API, TTS out)
     -> HTTP (this file)
     -> Agent (agent/companion.py)
         -> LLM / Memory / Tools / Personas
     -> SQLite

Run with `python server.py`, then open the printed address on your phone's
browser (same Wi-Fi network as wherever this is running), or deploy this
process somewhere reachable and open its public address instead.
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, request, send_from_directory

from agent.companion import Companion
from config.settings import ConfigurationError, load_settings
from conversation.manager import ConversationManager
from llm.base import LLMError
from llm.provider import get_llm
from memory.database import get_connection, init_db
from memory.memory_manager import MemoryManager
from memory.persona_manager import PersonaManager

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="")

_conversations: ConversationManager | None = None
_personas: PersonaManager | None = None
_companion: Companion | None = None
_current_conversation_id: int | None = None


def _init_state() -> None:
    global _conversations, _personas, _companion, _current_conversation_id

    settings = load_settings()
    conn = get_connection(settings.database_path)
    init_db(conn)

    _conversations = ConversationManager(conn)
    memories = MemoryManager(conn)
    _personas = PersonaManager(conn)
    llm = get_llm(settings)
    _companion = Companion(llm, _conversations, memories, personas=_personas)
    _current_conversation_id = _conversations.get_or_create_current("Daily chat").id


def _persona_json(persona) -> dict:
    return {
        "id": persona.id,
        "name": persona.name,
        "description": persona.description,
        "is_active": persona.is_active,
    }


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/api/bootstrap")
def bootstrap():
    persona = _personas.get_active_persona()
    return jsonify(
        {
            "conversation_id": _current_conversation_id,
            "persona": _persona_json(persona),
            "personas": [_persona_json(p) for p in _personas.list_personas()],
            "greeting": f"Hey, it's {persona.name}. What's on your mind?",
        }
    )


@app.get("/api/personas")
def list_personas():
    return jsonify([_persona_json(p) for p in _personas.list_personas()])


@app.post("/api/personas/<int:persona_id>/activate")
def activate_persona(persona_id: int):
    try:
        persona = _personas.set_active_persona(persona_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_persona_json(persona))


@app.post("/api/message")
def post_message():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Message must not be empty."}), 400

    try:
        reply = _companion.respond(_current_conversation_id, text)
    except LLMError as exc:
        return jsonify({"error": f"I couldn't reach the language model: {exc}"}), 502
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    persona = _personas.get_active_persona()
    return jsonify({"reply": reply, "persona": _persona_json(persona)})


def main() -> None:
    try:
        _init_state()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        raise SystemExit(1)

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    print(f"AI Companion voice server running on http://{host}:{port}")
    print("Open that address (use your machine's LAN IP instead of 0.0.0.0) on your phone's browser.")
    # threaded=False: this is a single-user app with one shared SQLite
    # connection and in-process "current conversation" state, not designed
    # for concurrent requests.
    app.run(host=host, port=port, threaded=False)


if __name__ == "__main__":
    main()
