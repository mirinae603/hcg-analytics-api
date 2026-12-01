"""The browser origins allowed to call the API: one list for HTTP (CORS) and the live voice socket.

CORSMiddleware (app/main.py) covers HTTP requests only; a WebSocket handshake carries an Origin
header but no CORS check, so the live voice socket (app/api/voice_live_ws.py) asks
origin_allowed() itself. It is defence in depth: the socket opens only with a ticket that needs a
signed-in user, and there are no cookies a foreign page could ride on.
"""
from __future__ import annotations

import re
from typing import Optional

from app.core.config import settings


def allowed_origins() -> list[str]:
    """The exact origins (CORS_ORIGINS, comma-separated)."""
    return [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]


def origin_regex() -> Optional[str]:
    """The pattern an origin may match instead (CORS_ORIGIN_REGEX), or None."""
    return settings.CORS_ORIGIN_REGEX or None


def origin_allowed(origin: Optional[str]) -> bool:
    """True when a browser at `origin` may call the API: one of allowed_origins(), or a whole
    match of origin_regex(), as CORSMiddleware decides. A request with no origin is refused."""
    if not origin:
        return False
    if origin in allowed_origins():
        return True
    pattern = origin_regex()
    return bool(pattern and re.fullmatch(pattern, origin))
