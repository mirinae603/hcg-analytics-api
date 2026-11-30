"""The voice conversation's audio routes: a spoken reply, and the few fixed phrases.

Included into app/ai/router.py's router, so like every AI route they need a login. Both are
plain `def`: the Azure call blocks, so FastAPI runs them in its thread pool.

    POST /ai/speak                  {"token": ...} -> the reply's audio. The token comes from
                                    the chat stream's `speech` event (app/ai/voice_reply.py);
                                    there is no way to send text, so the server only ever says
                                    words it wrote itself.
    GET  /ai/speak/phrases/{name}   one of voice_reply.PHRASES ("Sorry, I didn't catch that." ...),
                                    played when a question was not heard or a turn failed.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from app.ai import tts, voice_reply
from app.core.deps import get_current_user
from app.models import User

router = APIRouter()


class SpeakReq(BaseModel):
    # Extra fields are refused, not ignored, so {"token": ..., "text": ...} cannot look as if
    # it chose the words.
    model_config = ConfigDict(extra="forbid")
    token: str = Field(..., min_length=1, max_length=voice_reply.MAX_TOKEN_CHARS)


@router.post("/ai/speak")
def ai_speak(req: SpeakReq, user: User = Depends(get_current_user)):
    """The audio of one spoken reply. Never stored or cached: each reply is said once."""
    try:
        if not tts.configured():
            raise tts.SpeechError(503, tts.NOT_SET_UP)
        text = voice_reply.verify(req.token, user.id)
        audio, mime = tts.synthesise(text)
    except (tts.SpeechError, voice_reply.SpeechTokenError) as e:
        raise HTTPException(status_code=e.status, detail=e.message) from None
    return Response(content=audio, media_type=mime, headers={"Cache-Control": "no-store"})


@router.get("/ai/speak/phrases/{name}")
def ai_speak_phrase(name: str):
    """A fixed phrase's audio. The same for everyone and kept in memory (tts.cached_audio). The
    browser keeps it for the page load itself, so it is sent with no-cache: after a change of
    voice or words the next page load hears the new audio at once, never an hour-old copy."""
    if name not in voice_reply.PHRASES:
        raise HTTPException(status_code=404, detail="There is no such phrase.")
    try:
        audio, mime = tts.cached_audio(voice_reply.PHRASES[name])
    except tts.SpeechError as e:
        raise HTTPException(status_code=e.status, detail=e.message) from None
    return Response(content=audio, media_type=mime, headers={"Cache-Control": "private, no-cache"})
