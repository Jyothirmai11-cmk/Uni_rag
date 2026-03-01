from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.config import settings
import logging

logger = logging.getLogger(__name__)

api_key = settings.ELEVENLABS_API_KEY
agent_id = settings.ELEVENLABS_AGENT_ID

if not api_key or not agent_id:
    raise HTTPException(
        status_code=500,
        detail="ELEVENLABS_API_KEY and ELEVENLABS_AGENT_ID must be configured.",
    )

router = APIRouter(prefix="/api/voice", tags=["voice"])
if settings.ELEVENLABS_AGENT_ID:
    logger.info("Voice agent router initialized and ready. Endpoint: /api/voice/agent | ElevenLabs agent connected=True")
else:
    logger.warning("Voice agent router initialized. Endpoint: /api/voice/agent | ElevenLabs agent connected=False (missing ELEVENLABS_AGENT_ID)")


class AgentConversationRequest(BaseModel):
    text: Optional[str] = None
    audio_base64: Optional[str] = None


@router.post(
    "/agent",
    summary="Proxy to ElevenLabs Agent Conversation API",
)
async def voice_agent(payload: AgentConversationRequest):
    """
    This endpoint proxies requests to ElevenLabs Agent Conversation API.
    It replaces manual STT + TTS layers.
    The ElevenLabs Agent now handles:

    - Speech-to-text
    - Conversation memory
    - Response generation
    - Text-to-speech
    """
    has_text = bool(payload.text and payload.text.strip())
    has_audio = bool(payload.audio_base64 and payload.audio_base64.strip())

    if has_text and has_audio:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'text' OR 'audio_base64', not both.",
            )
    if not has_text and not has_audio:
        raise HTTPException(
            status_code=400,
            detail="Either 'text' or 'audio_base64' must be provided.",
            )
    if has_text:
        request_type = "text"
        eleven_payload = {
            "input": {
                "text": payload.text
                }
                }
    elif has_audio:
        request_type = "audio"
        eleven_payload = {
            "input": {
                "audio_base64": payload.audio_base64
                }
                }

    logger.info("voice_agent: request_type=%s | ElevenLabs agent connected=%s", request_type, bool(settings.ELEVENLABS_AGENT_ID)) # type: ignore

    url = f"https://api.elevenlabs.io/v1/agents/{agent_id}/conversation" # type: ignore

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                url,
                json=eleven_payload, # pyright: ignore[reportPossiblyUnboundVariable]
                headers={
                    "xi-api-key": api_key, # type: ignore
                    "Content-Type": "application/json",
                },
            )
    except httpx.RequestError as exc:
        logger.error(
            "voice_agent: request_error=%s", exc.__class__.__name__
        )
        raise HTTPException(
            status_code=502,
            detail="Failed to reach ElevenLabs Agent Conversation API.",
        ) from exc

    if response.is_error:
        logger.error(
            "voice_agent: elevenlabs_error status=%s", response.status_code
        )
        try:
            error_body = response.json()
        except ValueError:
            error_body = {"detail": response.text}

        raise HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=error_body,
        )

    logger.info(
        "voice_agent: success status=%s", response.status_code
    )

    # ElevenLabs already returns structured JSON containing audio and transcript
    # information. We simply pass it straight through to the client.
    result = response.json()
    print("ELEVEN RESPONSE:", result)
    return result

