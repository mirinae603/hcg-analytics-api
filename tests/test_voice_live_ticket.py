# tests/test_voice_live_ticket.py — the ticket that opens a live conversation's socket
# (app/ai/voice_live_ticket.py) and the signing it shares with the speech token
# (app/ai/signed_token.py): a round trip, expiry, single use, tampering, the wrong version or
# length, a speech token refused as a ticket and the other way round, pruning, and a full store.
from __future__ import annotations

import pytest

from app.ai import signed_token, voice_live_ticket as T, voice_reply

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(T, "_used", {})


def refused(ticket, why, now=NOW):
    with pytest.raises(T.TicketRefused) as e:
        T.redeem(ticket, now=now)
    assert e.value.args[0] == why


def test_a_ticket_names_its_user_once():
    ticket = T.issue(7, now=NOW)
    assert ticket.startswith("v1.") and len(ticket) <= T.MAX_TICKET_CHARS
    assert T.redeem(ticket, now=NOW + 1) == 7
    refused(ticket, "used", now=NOW + 2)


def test_two_tickets_of_one_user_are_two_tickets():
    a, b = T.issue(7, now=NOW), T.issue(7, now=NOW)
    assert a != b and T.redeem(a, now=NOW) == 7 and T.redeem(b, now=NOW) == 7


def test_a_ticket_expires_after_its_ttl():
    ticket = T.issue(7, now=NOW)
    refused(ticket, "expired", now=NOW + T.TICKET_TTL_S)
    assert T.TICKET_TTL_S == 30


def test_a_changed_ticket_is_forged():
    version, payload, sig = T.issue(7, now=NOW).split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    refused(f"{version}.{payload}.{flipped}", "forged")
    other = T.issue(8, now=NOW).split(".")[1]
    refused(f"{version}.{other}.{sig}", "forged")


@pytest.mark.parametrize("ticket", ["", "v1", "v1.a.b.c", "v2.YWJj.YWJj", "v1.@@@.YWJj", None, 7,
                                    "x" * (T.MAX_TICKET_CHARS + 1)])
def test_a_ticket_that_is_not_one_is_unreadable(ticket):
    refused(ticket, "unreadable")


@pytest.mark.parametrize("claims", [{"u": "7", "j": "abc"}, {"u": 7}, {"u": True, "j": "abc"}, {"j": "abc"},
                                    {"u": 7, "j": ""}])
def test_signed_claims_without_a_user_and_an_id_are_unreadable(claims):
    refused(signed_token.sign(claims, T._KEY_LABEL, 30, now=NOW), "unreadable")


def test_a_speech_token_is_no_ticket_and_a_ticket_no_speech_token():
    refused(voice_reply.sign("Hello there.", 7, now=NOW), "forged")
    with pytest.raises(voice_reply.SpeechTokenError) as e:
        voice_reply.verify(T.issue(7, now=NOW), 7, now=NOW)
    assert e.value.status == 403


def test_expired_tickets_are_forgotten_and_a_full_store_refuses(monkeypatch):
    monkeypatch.setattr(T, "MAX_REMEMBERED_TICKETS", 2)
    T.redeem(T.issue(1, now=NOW), now=NOW)
    T.redeem(T.issue(2, now=NOW), now=NOW)
    refused(T.issue(3, now=NOW), "full", now=NOW + 1)
    # once the first two have expired they are pruned, and a new one is taken
    later = NOW + T.TICKET_TTL_S
    assert T.redeem(T.issue(3, now=later), now=later) == 3 and len(T._used) == 1


def test_the_signing_errors_are_distinct():
    token = signed_token.sign({"x": 1}, b"label-a", 10, now=NOW)
    assert signed_token.verify(token, b"label-a", 512, now=NOW)["x"] == 1
    with pytest.raises(signed_token.TokenForged):
        signed_token.verify(token, b"label-b", 512, now=NOW)
    with pytest.raises(signed_token.TokenExpired):
        signed_token.verify(token, b"label-a", 512, now=NOW + 10)
    with pytest.raises(signed_token.TokenUnreadable):
        signed_token.verify(token, b"label-a", 8, now=NOW)
