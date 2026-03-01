# rag_fastapi/app/utils.py
import os
from datetime import datetime

ALLOWED_FILETYPES = {
    "pdf", "docx", "txt", "md", "csv", "json", "html", "xlsx", "png", "jpg", "jpeg"
}

def allowed_filetype(filename: str) -> bool:
    ext = os.path.splitext(filename)[-1].lower().replace(".", "")
    return ext in ALLOWED_FILETYPES

def get_filetype(filename: str) -> str:
    ext = os.path.splitext(filename)[-1].lower().replace(".", "")
    return ext

def now_utc() -> str:
    return datetime.utcnow().isoformat() + "Z"

def format_citations(contexts):
    citations = []
    for c in contexts:
        meta = c["metadata"]
        citations.append(f"[source: {meta['filename']} | chunk: {meta['chunk_index']}]")
    return citations