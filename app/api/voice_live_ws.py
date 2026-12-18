"""The live voice conversation's socket: /ai/voice-live/socket (app/ai/voice_live_bridge.py).

Not behind the login dependency the other AI routes share (app/api/api_router.py): a browser
cannot send an Authorization header on a WebSocket, and a sign-in token never goes in a URL. The
socket proves who it talks to itself, in order:

  1. the Origin is one the API serves (app/core/origins.py), else refused before it is accepted
     (the browser sees HTTP 403);
  2. the first message, within FIRST_MESSAGE_TIMEOUT_S, is {"type": "start", "ticket": ...}
     (else close 4408, or 4400 when it is anything else);
  3. the ticket, from POST /ai/voice-live/ticket with a login, is valid and not used before
     (app/ai/voice_live_ticket.py; else 4401);
  4. its user still exists (else 4401) and is approved (else 4403), re-read from the database
     like every login (deps.approved_user);
  5. live voice is set up (else `unavailable` not_configured and 4503), and the user has no other
     live conversation (an older one ends with 4409) and this replica has room
     (VOICE_LIVE_MAX_CONVERSATIONS, else `unavailable` busy and 4503).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Dict, Literal

from fastapi import APIRouter, Depends, HTTPException, WebSocket
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app.ai import voice_live_config, voice_live_ticket
from app.ai.voice_live_bridge import (CLOSE_BAD_FIRST_MESSAGE, CLOSE_FIRST_MESSAGE_TIMEOUT, CLOSE_NOT_APPROVED,
                                      CLOSE_TICKET, CLOSE_UNAVAILABLE, MAX_CLIENT_MESSAGE_BYTES, REPLACED,
                                      Conversation)
from app.core import database
from app.core.deps import approved_user
from app.core.origins import origin_allowed
from app.models import User

log = logging.getLogger(__name__)

router = APIRouter()

SOCKET_PATH = "/ai/voice-live/socket"
# How long an accepted socket has to send its start message.
FIRST_MESSAGE_TIMEOUT_S = 5.0


class StartMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["start"]
    ticket: str = Field(..., min_length=1, max_length=voice_live_ticket.MAX_TICKET_CHARS)


class _Registry:
    """The live conversations on this replica, one per user. All on the server's one event loop,
    so no lock is needed."""

    def __init__(self) -> None:
        self._by_user: Dict[int, Conversation] = {}

    def claim(self, user_id: int, conversation: Conversation, limit: int) -> bool:
        """Make `conversation` the user's live one: an older one of theirs is ended (replaced). False
        when this replica already holds `limit` conversations of other users."""
        older = self._by_user.get(user_id)
        if older is None and len(self._by_user) >= limit:
            return False
        if older is not None:
            older.request_end(REPLACED)
        self._by_user[user_id] = conversation
        return True

    def release(self, user_id: int, conversation: Conversation) -> None:
        if self._by_user.get(user_id) is conversation:
            del self._by_user[user_id]

    def __len__(self) -> int:
        return len(self._by_user)


_registry = _Registry()


def _load_user(session_factory: Callable[[], Any], user_id: int) -> User:
    """The ticket's user, in a short session of its own (closed before the conversation starts:
    only the user's id is read later)."""
    db = session_factory()
    try:
        return approved_user(db, user_id)
    finally:
        db.close()


async def _refuse(ws: WebSocket, code: int, reason: str = "") -> None:
    if reason:
        await ws.send_text(json.dumps({"type": "unavailable", "reason": reason}))
    await ws.close(code=code)


@router.websocket(SOCKET_PATH)
async def voice_live_socket(ws: WebSocket, session_factory=Depends(database.get_session_factory)):
    if not origin_allowed(ws.headers.get("origin")):
        await ws.close()
        return
    await ws.accept()
    try:
        first = await asyncio.wait_for(ws.receive(), FIRST_MESSAGE_TIMEOUT_S)
    except asyncio.TimeoutError:
        await ws.close(code=CLOSE_FIRST_MESSAGE_TIMEOUT)
        return
    if first.get("type") == "websocket.disconnect":
        return
    text = first.get("text")
    try:
        if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_CLIENT_MESSAGE_BYTES:
            raise ValueError("not a text frame")
        start = StartMessage.model_validate(json.loads(text))
    except (ValueError, ValidationError):
        await ws.close(code=CLOSE_BAD_FIRST_MESSAGE)
        return
    try:
        user_id = voice_live_ticket.redeem(start.ticket)
    except voice_live_ticket.TicketRefused as refused:
        log.info("voice_live.ticket_refused reason=%s", refused.args[0])
        await ws.close(code=CLOSE_TICKET)
        return
    try:
        user = await run_in_threadpool(_load_user, session_factory, user_id)
    except HTTPException as e:
        await ws.close(code=CLOSE_NOT_APPROVED if e.status_code == 403 else CLOSE_TICKET)
        return
    cfg = voice_live_config.settings()
    if cfg is None:
        await _refuse(ws, CLOSE_UNAVAILABLE, "not_configured")
        return
    conversation = Conversation(ws, user, cfg, session_factory)
    if not _registry.claim(user.id, conversation, cfg.max_conversations):
        await _refuse(ws, CLOSE_UNAVAILABLE, "busy")
        return
    try:
        await conversation.run()
    finally:
        _registry.release(user.id, conversation)
