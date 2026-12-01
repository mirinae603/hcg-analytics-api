"""The ticket that opens a live voice conversation's socket.

A browser cannot set an Authorization header on a WebSocket, and a sign-in token must never go
in a URL. So the browser first asks for a ticket over HTTPS, with its login (POST
/ai/voice-live/ticket, app/ai/router.py), and sends it in the socket's first message
(app/api/voice_live_ws.py). A ticket names its user, lasts TICKET_TTL_S and opens one socket:
redeem() remembers each ticket it took until it expires, and refuses it the second time.

Single use holds per replica: the tickets taken are kept in this process's memory. With more
than one replica, a ticket could be used once on each within its TICKET_TTL_S (RUNBOOK_HCG.md:
pin one replica, or accept that window).
"""
from __future__ import annotations

import secrets
import threading
import time
from typing import Dict, Optional

from app.ai import signed_token

# Long enough for the browser to open the socket after it got the ticket, short enough that a
# ticket seen in a log or a proxy is useless.
TICKET_TTL_S = 30
# The longest ticket read: one is about 120 characters.
MAX_TICKET_CHARS = 512
# Mixed into the signing key, so a ticket is never a speech token or a sign-in token, nor the
# other way round.
_KEY_LABEL = b"hcg-analytics/voice-live-ticket/v1"
# The most tickets remembered at once (each until it expires). Past it a ticket is refused, never
# forgotten early: forgetting one would let it be used again.
MAX_REMEMBERED_TICKETS = 10000

_used: Dict[str, int] = {}
_lock = threading.Lock()


class TicketRefused(Exception):
    """A ticket that does not open a conversation. The argument says why (logged, never shown):
    unreadable, forged, expired, used or full."""


def issue(user_id: int, now: Optional[float] = None) -> str:
    return signed_token.sign({"u": user_id, "j": secrets.token_urlsafe(12)}, _KEY_LABEL, TICKET_TTL_S, now)


def redeem(ticket: object, now: Optional[float] = None) -> int:
    """The user a ticket was issued to, the first time it is redeemed. TicketRefused otherwise."""
    at = time.time() if now is None else now
    try:
        claims = signed_token.verify(ticket, _KEY_LABEL, MAX_TICKET_CHARS, at)
    except signed_token.TokenUnreadable:
        raise TicketRefused("unreadable") from None
    except signed_token.TokenForged:
        raise TicketRefused("forged") from None
    except signed_token.TokenExpired:
        raise TicketRefused("expired") from None
    user_id, jti = claims.get("u"), claims.get("j")
    if not isinstance(user_id, int) or isinstance(user_id, bool) or not isinstance(jti, str) or not jti:
        raise TicketRefused("unreadable")
    with _lock:
        for old in [j for j, exp in _used.items() if exp <= at]:
            del _used[old]
        if jti in _used:
            raise TicketRefused("used")
        if len(_used) >= MAX_REMEMBERED_TICKETS:
            raise TicketRefused("full")
        _used[jti] = claims["e"]
    return user_id
