import os
import uvicorn
from app.main import app

# The largest WebSocket message accepted. The only socket is the live voice conversation's
# (/ai/voice-live/socket), whose largest frame is half a second of audio (16,000 bytes); the
# default (16 MiB) would let a peer that has not yet shown a ticket send 16 MiB messages.
WS_MAX_MESSAGE_BYTES = 65536

if __name__ == "__main__":
    # Cloud hosts (Render / Railway / Fly / Cloud Run / HF Spaces) inject $PORT.
    port = int(os.environ.get("PORT", 8000))
    # No per-message compression: raw audio does not compress, and compressing it costs CPU.
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False,
                ws_max_size=WS_MAX_MESSAGE_BYTES, ws_per_message_deflate=False)
