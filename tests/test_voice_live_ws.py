# tests/test_voice_live_ws.py — the live conversation's socket through the real app
# (app/api/voice_live_ws.py): the origin check before the handshake, the first-message timeout, a
# bad first message, the ticket (bad, expired, used, an unknown user), an account not approved,
# live voice not set up, a happy open to `ready`, a newer conversation replacing an older one,
# the per-replica cap, and that the route sits outside the bearer login. Also the one list of
# origins (app/core/origins.py) that CORS and the socket share.
from __future__ import annotations

import json

import pytest
from fastapi.routing import APIWebSocketRoute
from starlette.websockets import WebSocketDisconnect

from app.ai import voice_live_session, voice_live_ticket
from app.api import voice_live_ws as W
from app.api.api_router import api_router
from app.core import database
from app.core.origins import origin_allowed
from app.main import app
from app.models import User
from tests.conftest import ADMIN_EMAIL, signup
from tests.voice_live_fakes import FakeVoiceLive

ORIGIN = {"origin": "http://localhost:3000"}
PATH = W.SOCKET_PATH


@pytest.fixture()
def live(monkeypatch, anon_client, db_session_factory):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "speech-key-SECRET")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    for name in ("VOICE_LIVE", "AZURE_VOICELIVE_ENDPOINT", "AZURE_VOICELIVE_KEY", "VOICE_LIVE_MAX_CONVERSATIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(voice_live_ticket, "_used", {})
    monkeypatch.setattr(W, "_registry", W._Registry())
    app.dependency_overrides[database.get_session_factory] = lambda: db_session_factory
    upstreams = []

    async def connect(_cfg):
        upstreams.append(FakeVoiceLive())
        return upstreams[-1]

    monkeypatch.setattr(voice_live_session, "connect", connect)
    yield upstreams
    app.dependency_overrides.pop(database.get_session_factory, None)


def admin_id(db_session_factory) -> int:
    db = db_session_factory()
    try:
        return db.query(User).filter(User.email == ADMIN_EMAIL).first().id
    finally:
        db.close()


def closed_with(client, first=None, headers=ORIGIN):
    with client.websocket_connect(PATH, headers=headers) as ws:
        if first is not None:
            ws.send_bytes(first) if isinstance(first, bytes) else ws.send_text(first)
        with pytest.raises(WebSocketDisconnect) as e:
            while True:
                ws.receive_json()
    return e.value.code


def start(ticket):
    return json.dumps({"type": "start", "ticket": ticket})


@pytest.mark.parametrize("headers", [{}, {"origin": "https://evil.example"}, {"origin": "null"}])
def test_a_foreign_or_missing_origin_is_refused_before_the_handshake(live, anon_client, headers):
    with pytest.raises(WebSocketDisconnect):
        with anon_client.websocket_connect(PATH, headers=headers) as ws:
            ws.receive_text()
    assert live == []


def test_no_first_message_in_time_is_4408(live, anon_client, monkeypatch):
    monkeypatch.setattr(W, "FIRST_MESSAGE_TIMEOUT_S", 0.05)
    assert closed_with(anon_client) == 4408


@pytest.mark.parametrize("first", [b"\x00\x01", "not json", json.dumps({"type": "start"}),
                                   json.dumps({"type": "hello", "ticket": "x"}),
                                   json.dumps({"type": "start", "ticket": "x", "session_id": 1}),
                                   json.dumps({"type": "start", "ticket": "x" * 600}),
                                   json.dumps({"type": "start", "ticket": "x"}) + " " * 9000])
def test_a_bad_first_message_is_4400(live, anon_client, first):
    assert closed_with(anon_client, first) == 4400


def test_a_bad_expired_or_used_ticket_is_4401(live, anon_client, db_session_factory):
    assert closed_with(anon_client, start("v1.not.a-ticket")) == 4401
    expired = voice_live_ticket.issue(admin_id(db_session_factory), now=1.0)
    assert closed_with(anon_client, start(expired)) == 4401
    assert closed_with(anon_client, start(voice_live_ticket.issue(424242))) == 4401          # no such user
    ticket = voice_live_ticket.issue(admin_id(db_session_factory))
    with anon_client.websocket_connect(PATH, headers=ORIGIN) as ws:
        ws.send_text(start(ticket))
        assert ws.receive_json()["type"] == "ready"
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json() == {"type": "ended", "reason": "user"}
    assert closed_with(anon_client, start(ticket)) == 4401                                    # used


def test_an_account_not_approved_is_4403(live, anon_client, db_session_factory):
    assert signup(anon_client, email="pending@example.com").status_code == 200
    db = db_session_factory()
    try:
        pending = db.query(User).filter(User.email == "pending@example.com").first().id
    finally:
        db.close()
    assert closed_with(anon_client, start(voice_live_ticket.issue(pending))) == 4403


def test_not_set_up_is_unavailable_and_4503(live, anon_client, db_session_factory, monkeypatch):
    ticket = voice_live_ticket.issue(admin_id(db_session_factory))
    monkeypatch.setenv("VOICE_LIVE", "off")
    with anon_client.websocket_connect(PATH, headers=ORIGIN) as ws:
        ws.send_text(start(ticket))
        assert ws.receive_json() == {"type": "unavailable", "reason": "not_configured"}
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
    assert e.value.code == 4503 and live == []


def test_a_good_ticket_opens_a_conversation_to_ready(live, anon_client, db_session_factory):
    with anon_client.websocket_connect(PATH, headers=ORIGIN) as ws:
        ws.send_text(start(voice_live_ticket.issue(admin_id(db_session_factory))))
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["input_rate"] == 16000 and ready["output_rate"] == 24000
        assert len(W._registry) == 1
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json()["type"] == "ended"
    assert len(live) == 1 and live[0].sent[0]["type"] == "session.update"


def test_a_newer_conversation_replaces_the_older_and_the_cap_says_busy(live, anon_client, db_session_factory,
                                                                        monkeypatch):
    uid = admin_id(db_session_factory)
    with anon_client.websocket_connect(PATH, headers=ORIGIN) as older:
        older.send_text(start(voice_live_ticket.issue(uid)))
        assert older.receive_json()["type"] == "ready"
        with anon_client.websocket_connect(PATH, headers=ORIGIN) as newer:
            newer.send_text(start(voice_live_ticket.issue(uid)))
            assert newer.receive_json()["type"] == "ready"
            assert older.receive_json() == {"type": "ended", "reason": "replaced"}
            with pytest.raises(WebSocketDisconnect) as e:
                older.receive_json()
            assert e.value.code == 4409
            # one conversation at most on this replica: another user is told it is busy
            monkeypatch.setenv("VOICE_LIVE_MAX_CONVERSATIONS", "1")
            assert signup(anon_client, email="second@example.com").status_code == 200
            db = db_session_factory()
            try:
                other = db.query(User).filter(User.email == "second@example.com").first()
                other.status = "approved"
                db.commit()
                other_id = other.id
            finally:
                db.close()
            with anon_client.websocket_connect(PATH, headers=ORIGIN) as third:
                third.send_text(start(voice_live_ticket.issue(other_id)))
                assert third.receive_json() == {"type": "unavailable", "reason": "busy"}
                with pytest.raises(WebSocketDisconnect) as e:
                    third.receive_json()
                assert e.value.code == 4503
            newer.send_text(json.dumps({"type": "end"}))
            assert newer.receive_json()["type"] == "ended"


def test_the_socket_is_outside_the_bearer_login():
    # Newer FastAPI keeps included routers lazily: the include's own dependencies are on its context.
    (included,) = [r for r in api_router.routes if getattr(r, "original_router", None) is W.router]
    assert included.include_context.dependencies == []
    (route,) = [r for r in W.router.routes if isinstance(r, APIWebSocketRoute)]
    assert route.path == PATH and [d.call for d in route.dependant.dependencies] == [database.get_session_factory]
    # and the ticket that opens it does need the login (tests/test_voice_routes.py calls it signed out)


# ---------- the origins ----------
@pytest.mark.parametrize("origin, allowed", [
    ("http://localhost:3000", True), ("https://hcg.bidezy.com", True),
    ("https://polite-sea-0a1b2c3d4.azurestaticapps.net", True),
    ("https://evil.example", False), ("https://azurestaticapps.net.evil.example", False), ("", False), (None, False),
])
def test_one_list_of_origins(origin, allowed):
    assert origin_allowed(origin) is allowed


@pytest.mark.parametrize("origin, allowed", [("http://localhost:3000", True),
                                             ("https://polite-sea-0a1b2c3d4.azurestaticapps.net", True),
                                             ("https://evil.example", False)])
def test_http_cors_is_unchanged(anon_client, origin, allowed):
    r = anon_client.options("/health", headers={"origin": origin, "access-control-request-method": "GET"})
    assert (r.headers.get("access-control-allow-origin") == origin) is allowed
    assert "access-control-allow-credentials" not in r.headers
