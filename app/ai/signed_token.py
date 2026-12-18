"""Short-lived tokens the server signs for itself: claims, an expiry and an HMAC signature.

Two kinds use it, each with its own key label, so one can never pass for the other (or for a
sign-in token, though all three come from JWT_SECRET_KEY):

    app/ai/voice_reply.py        the speech token: lets one user hear one spoken reply.
    app/ai/voice_live_ticket.py  the live-voice ticket: lets one user open one live
                                 conversation socket.

A token is "v1.<payload>.<signature>": the payload is the claims as compact JSON with the
expiry "e" (whole seconds since the epoch) added, both parts base64url without padding, and the
signature an HMAC-SHA256 of "v1.<payload>" under HMAC(JWT_SECRET_KEY, label). The key is read at
call time, like the JWT code, so a test or a rotated secret takes effect at once.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import time
from typing import Any, Dict, Optional

from app.core.config import settings

VERSION = "v1"
_B64URL = re.compile(r"^[A-Za-z0-9_-]+$")


class TokenError(Exception):
    """A token that cannot be used."""


class TokenUnreadable(TokenError):
    """Not a token of this format, or its claims are not a JSON object with an expiry."""


class TokenForged(TokenError):
    """Its signature is not this server's under this label."""


class TokenExpired(TokenError):
    """Signed here, but past its expiry."""


def _key(label: bytes) -> bytes:
    return hmac.new(settings.JWT_SECRET_KEY.encode(), label, hashlib.sha256).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    if not _B64URL.match(text):
        raise TokenUnreadable()
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise TokenUnreadable() from None


def signature(signed_part: str, label: bytes) -> bytes:
    """The HMAC of "v1.<payload>" under `label`'s key."""
    return hmac.new(_key(label), signed_part.encode("ascii"), hashlib.sha256).digest()


def sign(claims: Dict[str, Any], label: bytes, ttl_s: float, now: Optional[float] = None) -> str:
    """A token for `claims` (JSON values, no key "e") that expires `ttl_s` seconds from now."""
    exp = int((time.time() if now is None else now) + ttl_s)
    payload = json.dumps({**claims, "e": exp}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    signed_part = f"{VERSION}.{_b64(payload)}"
    return f"{signed_part}.{_b64(signature(signed_part, label))}"


def verify(token: Any, label: bytes, max_chars: int, now: Optional[float] = None) -> Dict[str, Any]:
    """The claims of a token signed under `label`, its expiry "e" included. Raises
    TokenUnreadable (not a token, longer than `max_chars`, claims not an object with a whole
    expiry), TokenForged (not signed here under this label) or TokenExpired."""
    if not isinstance(token, str) or not token or len(token) > max_chars:
        raise TokenUnreadable()
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != VERSION:
        raise TokenUnreadable()
    payload_b64, sig_b64 = parts[1], parts[2]
    payload, sig = _unb64(payload_b64), _unb64(sig_b64)
    if not hmac.compare_digest(sig, signature(f"{VERSION}.{payload_b64}", label)):
        raise TokenForged()
    try:
        claims = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise TokenUnreadable() from None
    if not isinstance(claims, dict):
        raise TokenUnreadable()
    exp = claims.get("e")
    if not isinstance(exp, int) or isinstance(exp, bool):
        raise TokenUnreadable()
    if (time.time() if now is None else now) >= exp:
        raise TokenExpired()
    return claims
