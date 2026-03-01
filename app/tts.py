# rag_fastapi/app/tts.py

from elevenlabs.client import ElevenLabs
from elevenlabs.core.api_error import ApiError
from app.config import settings
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
import logging

logger = logging.getLogger(__name__)


def _resolve_voice_id(voice_id: str | None) -> str:
    """
    Returns a concrete ElevenLabs voice_id.
    Prefer caller-provided id, falling back to ELEVENLABS_VOICE_ID from settings.
    """
    candidate = (voice_id or settings.ELEVENLABS_VOICE_ID).strip()
    if not candidate:
        raise RuntimeError(
            "No ElevenLabs voice_id configured. "
            "Set ELEVENLABS_VOICE_ID in your .env or pass voice_id explicitly."
        )
    return candidate


def text_to_speech_stream(text: str, voice_id: str | None = None):
    if not settings.ELEVENLABS_API_KEY:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")

    client = ElevenLabs(api_key=settings.ELEVENLABS_API_KEY)
    resolved_voice = _resolve_voice_id(voice_id)

    try:
        logger.info("tts: requesting ElevenLabs audio, voice_id=%s", resolved_voice)
        upstream_stream = client.text_to_speech.stream(
            text=text,
            voice_id=resolved_voice,
            model_id="eleven_multilingual_v2",
        )
    except ApiError as exc:
        # Voice not found or auth issues before streaming begins.
        message = str(exc)
        logger.exception("tts: ElevenLabs stream() failed: %s", message)
        if "voice_not_found" in message or "voice_id" in message:
            raise HTTPException(
                status_code=400,
                detail=(
                    "ElevenLabs voice_id is invalid or unavailable. "
                    "Check ELEVENLABS_VOICE_ID and any requested voice."
                ),
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"ElevenLabs TTS error: {message}",
        ) from exc

    return StreamingResponse(upstream_stream, media_type="audio/mpeg")