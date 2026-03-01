import re
import time
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
# --- Voice formatting utility ---
def format_for_voice(text: str) -> str:
    """
    Clean and optimize RAG output for TTS/voice playback:
    - Remove markdown (bold, italics, headers, tables, etc.)
    - Remove URLs
    - Remove citation markers like [source: ...]
    - Remove chunk references
    - Replace multiple line breaks with single spacing
    - Limit to 800 chars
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
    # Limit to 800 chars
    summary = text.strip()
    if len(summary) > 800:
        summary = summary[:797] + "..."
    return summary
# --- RAG endpoint for university assistant ---
from fastapi import Body

class UniversityRagRequest(BaseModel): # type: ignore
    query: str

# Move endpoint definition after router and AskResponse are defined

# rag_fastapi/app/main.py

from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException, Request, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from typing import List
from pydantic import BaseModel
from app.config import settings
from app.loaders import load_and_chunk_files
from app.embedding import embed_chunks
from app.vectordb import  add_documents
from app.rag_engine import RAGEngine
from app.utils import allowed_filetype, now_utc
from app.routes.eleven_agent import router as eleven_agent_router
from app.routes.agent_tools import router as agent_tools_router
import logging

app = FastAPI()

# Basic configuration for the root logger
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    filename="app.log",
    filemode="a",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Specific logger for this module
logger = logging.getLogger(__name__)

router = APIRouter()
rag_engine = RAGEngine()


class ChatRequest(BaseModel):
    question: str


class AskRequest(BaseModel):
    question: str
    conversation_id: str



class AskResponse(BaseModel):
    answer: str


@router.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    logger.info("upload endpoint called with %d files", len(files) if files else 0)
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    chunks_indexed = 0
    docs = []
    for file in files:
        if not allowed_filetype(file.filename): # pyright: ignore[reportArgumentType]
            logger.warning("upload: unsupported file type filename=%s", file.filename)
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.filename}")
        try:
            file_bytes = await file.read()
            file_chunks = load_and_chunk_files(file.filename, file_bytes) # pyright: ignore[reportArgumentType]
            docs.extend(file_chunks)
        except Exception:
            logger.exception("upload: failed to process filename=%s", file.filename)
            raise HTTPException(status_code=422, detail=f"Failed to process {file.filename}")
    if not docs:
        raise HTTPException(status_code=422, detail="No text extracted from files.")
    embeddings = embed_chunks([d["text"] for d in docs])
    add_documents(docs, embeddings)
    chunks_indexed = len(docs)
    logger.info("upload: successfully indexed %d chunks", chunks_indexed)
    return JSONResponse({"status": "success", "chunks_indexed": chunks_indexed})

@router.post("/chat")
async def chat(body: ChatRequest, stream: bool = Query(True)):
    question = body.question
    logger.info("chat endpoint called stream=%s", stream)
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' in request body.")
    if not stream:
        answer = "".join(rag_engine.answer(question, stream=False))
        return {"answer": answer}
    def event_stream():
        yield from rag_engine.answer(question, stream=True)
    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/api/v1/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    """
    Non-streaming RAG question endpoint for webhook integrations (e.g., ElevenLabs Agent).

    Accepts a question and conversation_id, runs RAG retrieval + non-streaming
    LLM generation, and returns the final answer text only.
    """
    question = (body.question or "").strip()
    logger.info("ask endpoint called conversation_id=%s", body.conversation_id)
    if not question:
        raise HTTPException(
            status_code=400,
            detail={"error": "Field 'question' must be a non-empty string."},
        )

    try:
        contexts = rag_engine.retrieve(question)
        answer_text = rag_engine.generate(question, contexts, stream=False)
        return AskResponse(answer=answer_text)
    except HTTPException:
        # Preserve any explicit HTTP errors raised downstream.
        raise
    except Exception as exc:
        logger.exception("ask endpoint failed error=%s", exc.__class__.__name__)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to generate answer.", "code": "INTERNAL_ERROR"},
        )

@router.get("/health")
def health():
    return {"status": "ok", "time": now_utc()}


# --- Main FastAPI app ---
app = FastAPI()
app.include_router(router)
app.include_router(eleven_agent_router)
app.include_router(agent_tools_router)


@app.on_event("startup")
async def log_registered_routes() -> None:
    """
    Temporary startup logging to verify that /api/voice/agent is registered.
    """
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = list(getattr(route, "methods", []) or [])
        logger.info("Route registered path=%s methods=%s", path, methods)
        if path == "/api/voice/agent" and "POST" in methods:
            logger.info("Voice agent route confirmed at startup path=%s methods=%s", path, methods)


# Place the university_rag_endpoint here, after router and AskResponse are defined
@router.post("/api/tools/university_rag", response_model=AskResponse)
async def university_rag_endpoint(payload: UniversityRagRequest = Body(...)):
    query = (payload.query or "").strip()
    if not query:
        return {"answer": "Please provide a valid query."}

    # Retrieve top 5 relevant chunks from ChromaDB
    try:
        contexts = rag_engine.retrieve(query)
    except Exception as exc:
        logger.error("university_rag_endpoint retrieval_failed: %s", exc.__class__.__name__)
        return {"answer": "An error occurred while retrieving context."}

    if not contexts:
        return {"answer": "The requested information is not available in the university knowledge base."}

    # Build prompt and get answer from Groq LLM
    try:
        answer_tokens = []
        for token in rag_engine.generate(query, contexts, stream=False):
            answer_tokens.append(token)
        raw_answer = "".join(answer_tokens).strip()
    except Exception as exc:
        logger.error("university_rag_endpoint generation_failed: %s", exc.__class__.__name__)
        return {"answer": "An error occurred while generating the answer."}

    # Hallucination prevention: check if answer is based on context
    not_available_phrase = "This information is not available in the current university documents."
    if (not raw_answer) or (not_available_phrase in raw_answer):
        return {"answer": "The requested information is not available in the university knowledge base."}

    # Format for voice (plain text, no markdown, no URLs, no citations, <800 chars)
    voice_answer = format_for_voice(raw_answer)
    if not voice_answer:
        voice_answer = "The requested information is not available in the university knowledge base."

    return {"answer": voice_answer}

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )

    def patch_binary_format(node):
        if isinstance(node, dict):
            if (
                node.get("type") == "string"
                and "contentMediaType" in node
                and node.get("format") is None
            ):
                node["format"] = "binary"
            for v in node.values():
                patch_binary_format(v)
        elif isinstance(node, list):
            for v in node:
                patch_binary_format(v)

    patch_binary_format(schema)
    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi  # type: ignore[method-assign]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# (Remove duplicate includes at the end)
