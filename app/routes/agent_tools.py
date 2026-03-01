import re
# --- Voice formatting utility ---
def format_for_voice(text: str) -> str:
    """
    Clean and optimize RAG output for TTS/voice playback:
    - Remove markdown (bold, italics, headers, tables, etc.)
    - Remove URLs
    - Remove citation markers like [source: ...]
    - Remove chunk references
    - Convert tables to summarized sentences
    - Replace multiple line breaks with single spacing
    - Limit to 6-8 sentences, max 1000 chars
    - Return clean plain text
    """
    if not text:
        return ""

    # Remove markdown tables (lines with | and ---)
    lines = text.splitlines()
    non_table_lines = []
    for line in lines:
        if re.match(r"^\s*\|.*\|\s*$", line):
            continue
        if re.match(r"^\s*-{3,}\s*$", line):
            continue
        non_table_lines.append(line)
    text = "\n".join(non_table_lines)

    # Remove markdown headers (lines starting with #)
    text = re.sub(r"^#+ .*", "", text, flags=re.MULTILINE)

    # Remove bold/italic markdown (**text**, *text*, __text__, _text_)
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)

    # Remove inline code and code blocks
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)
    text = re.sub(r"```[\s\S]*?```", "", text)

    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove citation markers like [source: ...] and [chunk: ...]
    text = re.sub(r"\[source:[^\]]*\]", "", text)
    text = re.sub(r"\[chunk:[^\]]*\]", "", text)

    # Remove any remaining []-style references
    text = re.sub(r"\[[^\]]*\]", "", text)

    # Remove extra whitespace and line breaks
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)

    # Limit to 6-8 sentences, max 1000 chars
    sentences = re.split(r"(?<=[.!?]) +", text)
    summary = " ".join(sentences[:8])
    summary = summary.strip()
    if len(summary) > 1000:
        summary = summary[:997] + "..."

    return summary
from typing import Optional, Dict, Any, List

import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.rag_engine import RAGEngine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tools", tags=["agent-tools"])

rag_engine = RAGEngine()


class UniversityRagToolRequest(BaseModel):
    query: str = Field(..., description="User question to answer from university documents")
    tenant_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@router.post(
    "/university_rag",
    summary="ElevenLabs Agent tool for university RAG queries",
)
async def university_rag_tool(payload: UniversityRagToolRequest, request: Request):
    """
    ElevenLabs Tool configuration (example):

    Tool name: university_rag_query
    URL: https://<my-domain>/api/tools/university_rag
    Method: POST
    Body example: {"query":"{{input.text}}","tenant_id":"{{conversation.metadata.tenant_id}}","session_id":"{{conversation.id}}"}
    """

    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    tenant_present = bool(payload.tenant_id)

    # Basic input validation for a non-empty query
    query = (payload.query or "").strip()
    if not query:
        logger.warning(
            "university_rag_tool invalid_input request_id=%s tenant_present=%s",
            request_id,
            tenant_present,
        )
        raise HTTPException(
            status_code=400,
            detail="Field 'query' must be a non-empty string.",
        )

    try:
        contexts = rag_engine.retrieve(query)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.error(
            "university_rag_tool retrieval_failed request_id=%s tenant_present=%s error=%s",
            request_id,
            tenant_present,
            exc.__class__.__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve university document context.",
        ) from exc

    # Escalate immediately when there is no RAG context at all.
    if not contexts:
        answer = (
            "I am unable to find information related to your request in the current university documents. "
            "Would you like me to connect you with a human administrator for further assistance?"
        )
        logger.info(
            "university_rag_tool handoff_no_context request_id=%s tenant_present=%s",
            request_id,
            tenant_present,
        )
        return {
            "answer": answer,
            "citations": [],
            "confidence": "low",
            "handoff_required": True,
            "handoff_reason": "Insufficient data in university documents",
        }

    # Generate an answer using the existing RAGEngine prompt and retrieval rules.
    try:
        answer_tokens: List[str] = []
        for token in rag_engine.generate(query, contexts, stream=False):
            answer_tokens.append(token)
        raw_answer = "".join(answer_tokens).strip()
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.error(
            "university_rag_tool generation_failed request_id=%s tenant_present=%s error=%s",
            request_id,
            tenant_present,
            exc.__class__.__name__,
        )
        raise HTTPException(
            status_code=502,
            detail="Failed to generate an answer from university documents.",
        ) from exc

    not_available_phrase = "This information is not available in the current university documents."
    answer_not_found = (not raw_answer) or (not_available_phrase in raw_answer)

    if answer_not_found:
        handoff_required = True
        handoff_reason: Optional[str] = "Insufficient data in university documents"
        answer_text = (
            "This information is not available in the current university documents. "
            "Would you like me to connect you with a human administrator for further assistance?"
        )
        confidence = "low"
    else:
        handoff_required = False
        handoff_reason = None
        answer_text = raw_answer
        confidence = "high"

    # --- Voice formatting: always return speech-optimized answer ---
    voice_answer = format_for_voice(answer_text)
    if not voice_answer:
        voice_answer = "Sorry, I could not find a suitable answer to speak aloud."

    # Build lightweight, speakable citation entries without exposing raw chunks.
    citations: List[str] = []
    for c in contexts:
        meta = c.get("metadata") or {}
        filename = meta.get("filename")
        chunk_index = meta.get("chunk_index")
        if filename is not None and chunk_index is not None:
            citations.append(f"[source: {filename} | chunk: {chunk_index}]")

    logger.info(
        "university_rag_tool success request_id=%s tenant_present=%s handoff_required=%s",
        request_id,
        tenant_present,
        handoff_required,
    )

    return {
        "answer": voice_answer,
        # Optionally, you may still return citations/confidence for text mode if needed
        # "citations": citations or None,
        # "confidence": confidence,
        # "handoff_required": handoff_required,
        # "handoff_reason": handoff_reason,
    }

